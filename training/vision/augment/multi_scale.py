"""Multi-scale augmentation utilities for YOLO-style training loops."""
from __future__ import annotations

from typing import Any, MutableMapping, Optional, Sequence

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

from .utils import clip_boxes, filter_boxes, xywhn_to_xyxy, xyxy_to_xywhn

Sample = MutableMapping[str, Any]


class MultiScaleAugmentor:
    """Resize images on-the-fly to support multi-scale training."""

    def __init__(
        self,
        sizes: Optional[Sequence[int]] = None,
        *,
        min_size: int = 320,
        max_size: int = 640,
        stride: int = 32,
        keep_ratio: bool = True,
        pad_value: int = 114,
        p: float = 1.0,
        min_visibility: float = 0.0,
        interpolation: Optional[int] = None,
    ) -> None:
        if sizes is not None and not sizes:
            raise ValueError("sizes must contain at least one element")
        if sizes is None and (min_size <= 0 or max_size < min_size):
            raise ValueError("min_size and max_size must define a positive range")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be within [0, 1]")

        if sizes is None:
            sizes = list(range(int(min_size), int(max_size) + stride, stride))
        self.sizes = [int(size) for size in sizes]
        if not self.sizes:
            raise ValueError("At least one target size must be defined")

        self.keep_ratio = keep_ratio
        self.pad_value = pad_value
        self.p = float(p)
        self.min_visibility = float(min_visibility)
        if interpolation is None and cv2 is not None:
            interpolation = cv2.INTER_LINEAR
        self.interpolation = interpolation

    def __call__(
        self,
        sample: Sample,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> Sample:
        if cv2 is None:
            raise ImportError(
                "OpenCV (cv2) is required for multi-scale augmentation but is not available."
            )

        rng = rng or np.random.default_rng()
        if rng.random() > self.p:
            return sample

        target_size = int(self.sizes[int(rng.integers(0, len(self.sizes)))])

        image = np.asarray(sample["img"])
        if image.ndim != 3:
            raise ValueError("sample['img'] must be a HxWxC array")
        orig_h, orig_w = image.shape[:2]
        if orig_h == 0 or orig_w == 0:
            return sample

        if self.keep_ratio:
            scale = min(target_size / orig_h, target_size / orig_w)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=self.interpolation)
            canvas = np.full((target_size, target_size, image.shape[2]), self.pad_value, dtype=image.dtype)
            pad_x = (target_size - new_w) // 2
            pad_y = (target_size - new_h) // 2
            canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
            final_img = canvas
        else:
            new_w = new_h = target_size
            pad_x = pad_y = 0
            final_img = cv2.resize(image, (target_size, target_size), interpolation=self.interpolation)

        boxes = xywhn_to_xyxy(np.asarray(sample.get("bboxes", [])), orig_w, orig_h)
        classes = np.asarray(sample.get("cls", []), dtype=np.float32)
        if classes.ndim == 2 and classes.shape[1] == 1:
            classes = classes.reshape(-1)
        elif classes.ndim > 1:
            raise ValueError("sample['cls'] must be a 1D array")

        if boxes.size:
            if classes.size == 0:
                classes = np.zeros((boxes.shape[0],), dtype=np.float32)
            elif classes.size != boxes.shape[0]:
                raise ValueError("Mismatch between number of boxes and class labels")
            if self.keep_ratio:
                boxes[:, [0, 2]] *= new_w / orig_w
                boxes[:, [1, 3]] *= new_h / orig_h
                boxes[:, [0, 2]] += pad_x
                boxes[:, [1, 3]] += pad_y
            else:
                boxes[:, [0, 2]] *= target_size / orig_w
                boxes[:, [1, 3]] *= target_size / orig_h

            clipped, mask = clip_boxes(boxes, target_size, target_size)
            boxes, classes = filter_boxes(
                clipped,
                classes,
                mask,
                min_visibility=self.min_visibility,
                image_area=float(target_size * target_size) if 0.0 < self.min_visibility < 1.0 else None,
            )
        else:
            boxes = np.empty((0, 4), dtype=np.float32)
            classes = np.empty((0,), dtype=np.float32)

        boxes_normalized = xyxy_to_xywhn(boxes, target_size, target_size)

        augmented = dict(sample)
        augmented["img"] = final_img
        augmented["bboxes"] = boxes_normalized.astype(np.float32)
        augmented["cls"] = classes.astype(np.float32)
        augmented["img_shape"] = final_img.shape[:2]
        augmented["multiscale_size"] = target_size

        if "augments" in augmented:
            augmented["augments"] = list(augmented["augments"]) + ["multi_scale"]
        else:
            augmented["augments"] = ["multi_scale"]

        return augmented
