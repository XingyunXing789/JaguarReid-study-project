"""Test-time augmentation and pooling tricks (Phase 5 deliverable).

Three inference-time upgrades that cost no re-training:

1. Horizontal flip TTA — run the backbone on the image AND its mirror,
   average the two feature vectors. Wildlife photos have no inherent
   left/right: a jaguar photographed facing left in the query set may face
   right in the gallery. Averaging views makes the embedding partially
   mirror-invariant for free. (Verified to HURT on non-mirror-symmetric
   synthetic data — enable only when the view is in-distribution.)

2. Multi-scale / multi-crop TTA — run the backbone at several input sizes
   (and optionally a resize+center-crop zoom-in view), average features.
   Mimics camera zoom / subject-distance variation: the same jaguar fills a
   different fraction of the frame in query vs gallery shots. Unlike
   mirroring, rescaling keeps the image plausible, so it is the safer
   default view family to try first on real data.

3. GeM (generalized-mean) pooling — replaces global average pooling with
       f_c = ( mean_{h,w} ( max(x_c, eps)^p ) )^(1/p)
   With p=1 this IS average pooling; as p -> inf it becomes max pooling.
   p in between (typical 3) sharpens the spatial pooling: strongly activated
   spot-sensitive feature channels get more say than background filler.

The numpy functions here are testable without torch; the torch pieces
(`GeMPool`, `extract_embeddings_multiview`) import lazily like embeddings.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TTAView:
    """One augmented view specification.

    resize: square side the image is resized to (must be fed to the backbone
        through the standard ImageNet normalization).
    crop: optional center-crop side applied AFTER resizing (None = keep the
        full resized frame). A resize-256/crop-224 view is the classic
        "zoom-in" multi-crop variant of a resize-224 view.
    flip: whether the view is horizontally mirrored.
    """

    resize: int
    crop: Optional[int] = None
    flip: bool = False


def build_multiscale_views(
    scales: Sequence[int] = (224, 256),
    flips: Sequence[bool] = (False,),
    center_crop_size: Optional[int] = None,
) -> List[TTAView]:
    """Enumerate multi-scale / multi-crop views.

    scales: full-frame sizes (one view per size per flip).
    center_crop_size: if given, adds one zoom-in view per flip — the image is
        resized to the LARGEST scale and center-cropped back to this size.
        This mimics camera zoom/subject-distance variation: the jaguar body
        fills a different fraction of the frame in query vs gallery shots.

    Note the flip default is (False,) — flip TTA must be opted in explicitly,
    because it is only justified when mirrored views are in-distribution
    (verified NEGATIVE on the synthetic spot task, journal 2026-12-09).
    """
    views: List[TTAView] = []
    for size in scales:
        if size <= 0:
            raise ValueError(f"scales must be positive, got {size}")
        for flip in flips:
            views.append(TTAView(resize=int(size), crop=None, flip=bool(flip)))
    if center_crop_size is not None:
        if max(scales) <= center_crop_size:
            raise ValueError(
                "center_crop_size must be smaller than the largest scale, "
                f"got crop {center_crop_size} vs max scale {max(scales)}"
            )
        for flip in flips:
            views.append(
                TTAView(resize=int(max(scales)), crop=int(center_crop_size), flip=bool(flip))
            )
    return views


def gem_pool(feature_maps: np.ndarray, p: float = 3.0, eps: float = 1e-12) -> np.ndarray:
    """Generalized-mean pooling over the spatial dimensions.

    Parameters
    ----------
    feature_maps: (N, C, H, W) array of spatial activations.
    p: pooling exponent. p=1 recovers average pooling; larger p moves
       toward max pooling. eps clamps negatives/zero activations so the
       p-th root stays defined.

    Returns
    -------
    (N, C) pooled descriptors.
    """
    x = np.asarray(feature_maps, dtype=float)
    if x.ndim != 4:
        raise ValueError(f"expected (N, C, H, W), got shape {x.shape}")
    clamped = np.clip(x, eps, None) ** p
    return clamped.mean(axis=(2, 3)) ** (1.0 / p)


def average_feature_views(views: List[np.ndarray]) -> np.ndarray:
    """Average feature matrices from several augmented views, then L2-normalize.

    This is the heart of TTA: every view is an equally noisy estimate of the
    same underlying identity descriptor, so their mean is a better one.

    views: list of (N, d) arrays — all from the same model, one per view.
    """
    if not views:
        raise ValueError("need at least one feature view")
    stacked = np.stack([np.asarray(v, dtype=float) for v in views], axis=0)
    mean = stacked.mean(axis=0)
    norms = np.linalg.norm(mean, axis=1, keepdims=True)
    return mean / np.clip(norms, 1e-12, None)


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The torch pieces of reid.tta need torch installed:\n"
            "  python -m pip install torch torchvision"
        ) from exc
    return torch


def GeMPool(p: float = 3.0, eps: float = 1e-6):
    """nn.Module version of gem_pool, drop-in for torchvision avgpool layers.

    Built as a factory so torch stays an optional dependency for the rest
    of the module. Output shape (N, C, 1, 1) matches torchvision's avgpool,
    so `model.avgpool = GeMPool(3.0)` works on ResNet without touching the
    forward pass.
    """
    torch = _require_torch()
    import torch.nn as nn

    class _GeMPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = float(p)
            self.eps = float(eps)

        def forward(self, x):
            clamped = torch.clamp(x, min=self.eps)
            return clamped.pow(self.p).mean(dim=(2, 3), keepdim=True).pow(1.0 / self.p)

    return _GeMPool()


def swap_in_gem_pool(model, p: float = 3.0):
    """Replace model.avgpool with GeM pooling. Returns the model in place."""
    model.avgpool = GeMPool(p=p)
    return model


def extract_embeddings_multiview(
    model,
    image_paths: List[str],
    views: Sequence[TTAView],
    batch_size: int = 32,
    normalize_per_view: bool = True,
) -> np.ndarray:
    """Embeddings averaged over an explicit list of augmented views.

    Generalizes flip TTA: each TTAView describes one (resize, crop, flip)
    pass through the backbone. Features are (optionally) L2-normalized per
    view, averaged across views, then L2-normalized again so the result
    plugs straight into cosine similarity.
    """
    import torch
    from PIL import Image
    from torchvision import transforms

    if not views:
        raise ValueError("need at least one TTAView")

    model.eval()
    device = next(model.parameters()).device

    view_features = []
    with torch.no_grad():
        for view in views:
            tf = transforms.Compose(
                [
                    transforms.Resize((view.resize, view.resize)),
                    *(
                        [transforms.CenterCrop(view.crop)]
                        if view.crop is not None
                        else []
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
            chunks = []
            # Open images per batch: on real data (3,000+ files) holding every
            # PIL handle at once can exhaust the OS file descriptor limit.
            for start in range(0, len(image_paths), batch_size):
                batch = []
                for path in image_paths[start : start + batch_size]:
                    with Image.open(path) as img:
                        batch.append(tf(img.convert("RGB")))
                batch = torch.stack(batch).to(device)
                if view.flip:
                    batch = torch.flip(batch, dims=[3])  # mirror left/right
                features = model(batch)
                chunks.append(features.cpu().numpy())
            feats = np.concatenate(chunks, axis=0)
            if normalize_per_view:
                norms = np.linalg.norm(feats, axis=1, keepdims=True)
                feats = feats / np.clip(norms, 1e-12, None)
            view_features.append(feats)
    return average_feature_views(view_features)


def extract_embeddings_tta(
    model,
    image_paths: List[str],
    batch_size: int = 32,
    flips=(False, True),
    normalize_per_view: bool = True,
) -> np.ndarray:
    """Embeddings averaged over augmented views (horizontal flip TTA).

    Thin wrapper around extract_embeddings_multiview for the single-scale
    flip case.
    """
    views = build_multiscale_views(scales=(224,), flips=flips)
    return extract_embeddings_multiview(
        model,
        image_paths,
        views,
        batch_size=batch_size,
        normalize_per_view=normalize_per_view,
    )
