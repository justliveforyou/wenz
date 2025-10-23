"""Custom augmentation module for mosquito detection training."""
from __future__ import annotations

from typing import List, Sequence

from .mosaic import MosaicAugmentor
from .multi_scale import MultiScaleAugmentor
from .random_crop import RandomCropAugmentor

__all__ = [
    "MosaicAugmentor",
    "RandomCropAugmentor",
    "MultiScaleAugmentor",
    "build_default_pipeline",
]


def build_default_pipeline(
    img_size: int,
    *,
    multiscale_sizes: Sequence[int] | None = None,
    mosaic_prob: float = 0.5,
    crop_prob: float = 0.5,
) -> List[object]:
    """Create a default set of augmentations for mosquito detection training."""
    augmentations: list[object] = []

    if mosaic_prob > 0.0:
        augmentations.append(MosaicAugmentor(img_size=img_size, p=mosaic_prob))

    if crop_prob > 0.0:
        augmentations.append(RandomCropAugmentor(p=crop_prob))

    if multiscale_sizes:
        augmentations.append(MultiScaleAugmentor(sizes=multiscale_sizes))

    return augmentations
