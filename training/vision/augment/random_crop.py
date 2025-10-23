"""Random crop augmentation compatible with Ultralytics YOLO dataloaders."""
from __future__ import annotations

from typing import Any, MutableMapping, Optional

import numpy as np

from .utils import clip_boxes, filter_boxes, xywhn_to_xyxy, xyxy_to_xywhn

Sample = MutableMapping[str, Any]


class RandomCropAugmentor:
    """Perform random spatial crops while maintaining YOLO label compatibility."""

    def __init__(
        self,
        scale: tuple[float, float] = (0.7, 1.0),
        p: float = 0.5,
        min_visibility: float = 0.05,
        max_trials: int = 10,
    ) -> None:
        if scale[0] <= 0 or scale[1] <= 0 or scale[0] > scale[1]:
            raise ValueError("scale must contain positive values in ascending order")
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in the range [0, 1]")
        if max_trials <= 0:
            raise ValueError("max_trials must be greater than 0")

        self.scale = scale
        self.p = float(p)
        self.min_visibility = float(min_visibility)
        self.max_trials = int(max_trials)

    def __call__(
        self,
        sample: Sample,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> Sample:
        rng = rng or np.random.default_rng()
        if rng.random() > self.p:
            return sample

        img = np.asarray(sample["img"])
        if img.ndim != 3:
            raise ValueError("sample['img'] must be a HxWxC array")
        height, width = img.shape[:2]
        if height == 0 or width == 0:
            return sample

        boxes = xywhn_to_xyxy(np.asarray(sample.get("bboxes", [])), width, height)
        classes = np.asarray(sample.get("cls", []), dtype=np.float32)
        if classes.ndim == 2 and classes.shape[1] == 1:
            classes = classes.reshape(-1)
        elif classes.ndim > 1:
            raise ValueError("sample['cls'] must be a 1D array")

        has_boxes = boxes.size > 0
        if has_boxes:
            if classes.size == 0:
                classes = np.zeros((boxes.shape[0],), dtype=np.float32)
            elif classes.size != boxes.shape[0]:
                raise ValueError("Mismatch between number of boxes and class labels")

        chosen_crop: Optional[tuple[int, int, int, int]] = None
        final_boxes = np.empty((0, 4), dtype=np.float32)
        final_classes = np.empty((0,), dtype=np.float32)

        for _ in range(self.max_trials):
            scale_w = rng.uniform(*self.scale)
            scale_h = rng.uniform(*self.scale)
            crop_w = min(width, max(1, int(round(width * scale_w))))
            crop_h = min(height, max(1, int(round(height * scale_h))))

            if crop_w == width and crop_h == height:
                offset_x = 0
                offset_y = 0
            else:
                offset_x = int(rng.integers(0, width - crop_w + 1))
                offset_y = int(rng.integers(0, height - crop_h + 1))

            if not has_boxes:
                chosen_crop = (offset_x, offset_y, crop_w, crop_h)
                break

            adjusted = boxes.copy()
            adjusted[:, [0, 2]] -= offset_x
            adjusted[:, [1, 3]] -= offset_y

            clipped, mask = clip_boxes(adjusted, crop_w, crop_h)
            filtered_boxes, filtered_cls = filter_boxes(
                clipped,
                classes,
                mask,
                min_visibility=self.min_visibility,
                image_area=float(crop_w * crop_h) if 0.0 < self.min_visibility < 1.0 else None,
            )

            if filtered_boxes.size == 0:
                continue

            chosen_crop = (offset_x, offset_y, crop_w, crop_h)
            final_boxes = filtered_boxes
            final_classes = filtered_cls.astype(np.float32)
            break

        if chosen_crop is None:
            return sample

        offset_x, offset_y, crop_w, crop_h = chosen_crop
        cropped_img = img[offset_y:offset_y + crop_h, offset_x:offset_x + crop_w]

        if has_boxes and final_boxes.size == 0:
            # No boxes survived the crop after repeated trials
            return sample

        if not has_boxes:
            final_boxes = np.empty((0, 4), dtype=np.float32)
            final_classes = np.empty((0,), dtype=np.float32)

        boxes_normalized = xyxy_to_xywhn(final_boxes, crop_w, crop_h)

        augmented = dict(sample)
        augmented["img"] = cropped_img
        augmented["bboxes"] = boxes_normalized.astype(np.float32)
        augmented["cls"] = final_classes.astype(np.float32)
        augmented["img_shape"] = cropped_img.shape[:2]

        if "augments" in augmented:
            augmented["augments"] = list(augmented["augments"]) + ["random_crop"]
        else:
            augmented["augments"] = ["random_crop"]

        return augmented
