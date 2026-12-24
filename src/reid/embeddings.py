"""Embedding extraction with an off-the-shelf backbone (Phase 3 deliverable).

Requires torch + torchvision. Import lazily so the rest of the repo (metrics,
splits, tests) runs on a machine without GPU or torch installed.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _require_torch():
    try:
        import torch
        import torchvision
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "This module needs torch and torchvision. Install with:\n"
            "  python -m pip install torch torchvision\n"
            "(CPU wheels are fine for learning-sized datasets.)"
        ) from exc
    return torch, torchvision


def build_backbone(model_name: str = "resnet50", pretrained: bool = True):
    """Return a backbone that maps a batch of images to feature vectors.

    The classification head is replaced by identity: the penultimate pooling
    output is used as the embedding. For ImageNet models this is a strong
    off-the-shelf baseline before any metric learning (Phase 4).
    """
    _, torchvision = _require_torch()
    import torch.nn as nn

    # "DEFAULT" asks torchvision for each model's own default ImageNet weights.
    # Hardcoding "IMAGENET1K_V2" broke resnet18 (which only ships V1) with a
    # KeyError, so weight selection must stay model-specific.
    weights = "DEFAULT" if pretrained else None
    if model_name == "resnet50":
        model = torchvision.models.resnet50(weights=weights)
        model.fc = nn.Identity()
        feature_dim = 2048
    elif model_name == "resnet18":
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Identity()
        feature_dim = 512
    else:
        raise ValueError(f"Unsupported backbone '{model_name}'. Try resnet18/resnet50.")
    return model, feature_dim


def build_eval_transform(image_size: int = 224):
    """The standard inference pipeline: square resize -> tensor -> ImageNet norm.

    Shared by extraction AND by metric-learning training loops, so a model is
    always fed exactly the same preprocessing it will see at eval time. A
    train/eval preprocessing mismatch would silently shift the feature
    distribution — the same class of bug as a protocol leak, just quieter.
    """
    from torchvision import transforms

    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def extract_embeddings(
    model, image_paths: List[str], batch_size: int = 32, image_size: int = 224
) -> np.ndarray:
    """Compute L2-normalized embeddings for a list of image files.

    `image_size` is the square side every image is resized to before the
    backbone. ResNet's final average pooling is adaptive, so ANY size works
    — but the features change: lower resolution blurs away spot-level detail
    (the jaguar coat signal lives in small-scale geometry), while larger
    inputs cost quadratic compute. This parameter exists so the Phase 6
    resolution sweep can measure the trade-off instead of assuming it.
    """
    import torch
    from PIL import Image

    transform = build_eval_transform(image_size)
    model.eval()
    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch = []
            for path in image_paths[start : start + batch_size]:
                img = Image.open(path).convert("RGB")
                batch.append(transform(img))
            features = model(torch.stack(batch).to(device))
            chunks.append(features.cpu().numpy())
    embeddings = np.concatenate(chunks, axis=0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-12, None)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """(N, d) embeddings -> (N, N) cosine similarity matrix."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.clip(norms, 1e-12, None)
    return unit @ unit.T
