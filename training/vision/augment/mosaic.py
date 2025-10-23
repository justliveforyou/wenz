"""Mosaic augmentation utilities compatible with Ultralytics YOLO dataloaders."""
from __future__ import annotations

from typing import Any, Callable, MutableMapping, Optional, Sequence

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

from .utils import clip_boxes, filter_boxes, xywhn_to_xyxy, xyxy_to_xywhn

Sample = MutableMapping[str, Any]


class MosaicAugmentor:
    """Apply YOLO-style mosaic augmentation to a training sample.

    Parameters
    ----------
    img_size:
        Target size (square) of the output image.
    mosaic_scale:
        Tuple describing the range of random scaling applied to each source
        image before stitching.
    p:
        Probability of performing the augmentation.
    pad_value:
        Fill value for the mosaic canvas.
    min_visibility:
        Either an absolute area (in pixels) or, when expressed as a fraction in
        ``(0, 1)``, the minimum relative area a bounding box must retain to be
        kept after mosaic placement and cropping.
    interpolation:
        OpenCV interpolation mode. Defaults to ``cv2.INTER_LINEAR`` when
        available.
    """

    def __init__(
        self,
        img_size: int = 640,
        mosaic_scale: tuple[float, float] = (0.5, 1.5),
        p: float = 1.0,
        pad_value: int = 114,
        min_visibility: float = 0.0,
        interpolation: Optional[int] = None,
    ) -> None:
        if img_size <= 0:
            raise ValueError("img_size must be a positive integer")
        if mosaic_scale[0] <= 0 or mosaic_scale[1] <= 0 or mosaic_scale[0] > mosaic_scale[1]:
            raise ValueError("mosaic_scale must be positive and in ascending order")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in the range [0, 1]")

        self.img_size = int(img_size)
        self.mosaic_scale = mosaic_scale
        self.p = float(p)
        self.pad_value = pad_value
        self.min_visibility = float(min_visibility)
        if interpolation is None and cv2 is not None:
            interpolation = cv2.INTER_LINEAR
        self.interpolation = interpolation

    def __call__(
        self,
        sample: Sample,
        *,
        candidates: Optional[Sequence[Sample]] = None,
        candidate_loader: Optional[Callable[[], Sample]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Sample:
        if cv2 is None:
            raise ImportError(
                "OpenCV (cv2) is required for mosaic augmentation but is not available."
            )

        rng = rng or np.random.default_rng()
        if rng.random() > self.p:
            return sample

        extras = self._resolve_candidates(sample, candidates, candidate_loader, rng)
        if len(extras) < 3:
            return sample

        pieces = [sample] + extras[:3]

        canvas_size = self.img_size * 2
        first_img = np.asarray(pieces[0]["img"])
        if first_img.ndim != 3:
            raise ValueError("sample['img'] must be a HxWxC array")

        channels = first_img.shape[2]
        mosaic_img = np.full(
            (canvas_size, canvas_size, channels),
            self.pad_value,
            dtype=first_img.dtype,
        )

        mosaic_boxes: list[np.ndarray] = []
        mosaic_classes: list[np.ndarray] = []

        xc = int(rng.uniform(self.img_size * 0.5, self.img_size * 1.5))
        yc = int(rng.uniform(self.img_size * 0.5, self.img_size * 1.5))

        for tile_index, piece in enumerate(pieces):
            img = np.asarray(piece["img"])
            if img.ndim != 3:
                raise ValueError("All samples must provide 3-channel images")

            h0, w0 = img.shape[:2]
            if h0 == 0 or w0 == 0:
                continue

            scale = rng.uniform(*self.mosaic_scale)
            if scale != 1.0:
                new_w = max(int(w0 * scale), 1)
                new_h = max(int(h0 * scale), 1)
                img = cv2.resize(img, (new_w, new_h), interpolation=self.interpolation)
            else:
                new_h, new_w = h0, w0

            h, w = img.shape[:2]
            boxes = xywhn_to_xyxy(np.asarray(piece.get("bboxes", [])), w0, h0)
            if boxes.size:
                if scale != 1.0:
                    boxes[:, [0, 2]] *= w / w0
                    boxes[:, [1, 3]] *= h / h0

            if tile_index == 0:  # top-left
                x1a = max(xc - w, 0)
                y1a = max(yc - h, 0)
                x2a = xc
                y2a = yc
                x1b = w - (x2a - x1a)
                y1b = h - (y2a - y1a)
            elif tile_index == 1:  # top-right
                x1a = xc
                y1a = max(yc - h, 0)
                x2a = min(xc + w, canvas_size)
                y2a = yc
                x1b = 0
                y1b = h - (y2a - y1a)
            elif tile_index == 2:  # bottom-left
                x1a = max(xc - w, 0)
                y1a = yc
                x2a = xc
                y2a = min(yc + h, canvas_size)
                x1b = w - (x2a - x1a)
                y1b = 0
            else:  # bottom-right
                x1a = xc
                y1a = yc
                x2a = min(xc + w, canvas_size)
                y2a = min(yc + h, canvas_size)
                x1b = 0
                y1b = 0

            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y1b + (y2a - y1a), x1b:x1b + (x2a - x1a)]

            if boxes.size == 0:
                continue

            boxes[:, [0, 2]] += x1a - x1b
            boxes[:, [1, 3]] += y1a - y1b

            cls_array = np.asarray(piece.get("cls", []), dtype=np.float32)
            if cls_array.ndim == 2 and cls_array.shape[1] == 1:
                cls_array = cls_array.reshape(-1)
            if cls_array.size == 0:
                cls_array = np.zeros((boxes.shape[0],), dtype=np.float32)
            elif cls_array.size != boxes.shape[0]:
                raise ValueError("Mismatch between number of boxes and class labels")

            clipped, mask = clip_boxes(boxes, canvas_size, canvas_size)
            filtered_boxes, filtered_cls = filter_boxes(
                clipped,
                cls_array,
                mask,
                min_visibility=self.min_visibility,
                image_area=float(canvas_size * canvas_size) if 0.0 < self.min_visibility < 1.0 else None,
            )

            if filtered_boxes.size:
                mosaic_boxes.append(filtered_boxes)
                mosaic_classes.append(filtered_cls.astype(np.float32))

        if mosaic_boxes:
            boxes_xyxy = np.concatenate(mosaic_boxes, axis=0)
            classes = np.concatenate(mosaic_classes, axis=0)
        else:
            boxes_xyxy = np.empty((0, 4), dtype=np.float32)
            classes = np.empty((0,), dtype=np.float32)

        # Random crop back to the target size
        offset_limit = canvas_size - self.img_size
        if offset_limit > 0:
            crop_x = int(rng.integers(0, offset_limit + 1))
            crop_y = int(rng.integers(0, offset_limit + 1))
        else:
            crop_x = crop_y = 0

        final_img = mosaic_img[crop_y:crop_y + self.img_size, crop_x:crop_x + self.img_size]

        if boxes_xyxy.size:
            boxes_xyxy = boxes_xyxy.copy()
            boxes_xyxy[:, [0, 2]] -= crop_x
            boxes_xyxy[:, [1, 3]] -= crop_y
            clipped_boxes, mask = clip_boxes(boxes_xyxy, self.img_size, self.img_size)
            boxes_xyxy, classes = filter_boxes(
                clipped_boxes,
                classes,
                mask,
                min_visibility=self.min_visibility,
                image_area=float(self.img_size * self.img_size) if 0.0 < self.min_visibility < 1.0 else None,
            )
        else:
            boxes_xyxy = np.empty((0, 4), dtype=np.float32)
            classes = np.empty((0,), dtype=np.float32)

        boxes_normalized = xyxy_to_xywhn(boxes_xyxy, self.img_size, self.img_size)

        augmented = dict(sample)
        augmented["img"] = final_img
        augmented["bboxes"] = boxes_normalized.astype(np.float32)
        augmented["cls"] = classes.astype(np.float32)
        augmented.pop("mosaic_candidates", None)

        if "augments" in augmented:
            augmented["augments"] = list(augmented["augments"]) + ["mosaic"]
        else:
            augmented["augments"] = ["mosaic"]

        augmented["img_shape"] = final_img.shape[:2]
        augmented["mosaic_center"] = (xc - crop_x, yc - crop_y)

        return augmented

    def _resolve_candidates(
        self,
        sample: Sample,
        candidates: Optional[Sequence[Sample]],
        candidate_loader: Optional[Callable[[], Sample]],
        rng: np.random.Generator,
    ) -> list[Sample]:
        pool: list[Sample] = []

        if candidates:
            pool.extend(candidates)

        if len(pool) < 3 and candidate_loader is not None:
            while len(pool) < 3:
                candidate = candidate_loader()
                if candidate is None:
                    break
                pool.append(candidate)

        if len(pool) < 3 and sample.get("mosaic_candidates"):
            extra_candidates = sample.get("mosaic_candidates")
            if isinstance(extra_candidates, Sequence):
                pool.extend(extra_candidates)  # type: ignore[arg-type]

        if len(pool) > 3:
            indices = rng.choice(len(pool), size=3, replace=False)
            pool = [pool[int(i)] for i in indices]

        return pool
