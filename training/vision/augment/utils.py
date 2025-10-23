"""Utility helpers for custom YOLO augmentation pipelines.

The helpers in this module operate on label dictionaries produced by Ultralytics
YOLO dataloaders. Each sample is assumed to be a dictionary containing at least
an ``img`` NumPy array with shape ``(H, W, 3)``, a ``bboxes`` array with
normalized ``xywh`` coordinates, and a ``cls`` array describing the class index
for every bounding box.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = [
    "xywhn_to_xyxy",
    "xyxy_to_xywhn",
    "clip_boxes",
    "filter_boxes",
]


def xywhn_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized ``xywh`` boxes to ``xyxy`` pixel coordinates."""
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    cx = boxes[:, 0] * width
    cy = boxes[:, 1] * height
    bw = boxes[:, 2] * width
    bh = boxes[:, 3] * height

    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0

    return np.stack((x1, y1, x2, y2), axis=1)


def xyxy_to_xywhn(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert ``xyxy`` pixel boxes to normalized ``xywh`` coordinates."""
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    cx = boxes[:, 0] + bw / 2.0
    cy = boxes[:, 1] + bh / 2.0

    boxes_n = np.stack((cx / width, cy / height, bw / width, bh / height), axis=1)
    return boxes_n.astype(np.float32)


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Clip ``xyxy`` boxes to image boundaries.

    Returns the clipped boxes and a boolean mask indicating which boxes remain
    valid (area greater than zero).
    """
    if boxes.size == 0:
        return boxes, np.zeros((0,), dtype=bool)

    boxes = boxes.copy().astype(np.float32)
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(width))
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(height))

    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    mask = (widths > 1e-6) & (heights > 1e-6)

    return boxes, mask


def filter_boxes(
    boxes: np.ndarray,
    classes: np.ndarray,
    mask: Optional[np.ndarray],
    min_visibility: float = 0.0,
    image_area: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter boxes and classes using a boolean mask and visibility threshold.

    ``min_visibility`` can be specified either as an absolute pixel area (values >= 1)
    or as a relative fraction of the output image area (values between 0 and 1).
    """
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=classes.dtype)

    if mask is not None:
        boxes = boxes[mask]
        classes = classes[mask]

    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=classes.dtype)

    if min_visibility <= 0.0:
        return boxes, classes

    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    visibility = widths * heights

    if 0.0 < min_visibility < 1.0:
        if image_area is None:
            raise ValueError("image_area must be provided when using a relative min_visibility.")
        threshold = min_visibility * image_area
    else:
        threshold = min_visibility

    keep = visibility >= threshold
    return boxes[keep], classes[keep]
