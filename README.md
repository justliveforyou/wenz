# Mosquito Detector Training Assets

This repository contains custom augmentation utilities and training presets for
building a single-class mosquito detector with the Ultralytics YOLOv8 and
YOLOv11 families. The code is organised so it can be dropped into an existing
training workflow without additional glue scripts.

## Augmentation Module

The module under `training/vision/augment/` provides:

- **MosaicAugmentor** – four-image mosaic composition with visibility-aware
  label pruning.
- **RandomCropAugmentor** – CPU-friendly random crops that keep labels in sync
  with the cropped region.
- **MultiScaleAugmentor** – on-the-fly resizing with optional letterboxing for
  multi-scale training schedules.

A helper `build_default_pipeline` is exposed for quickly assembling the three
augmentations into a ready-to-use list.

## Training Configurations

Four reference configuration files tailored for single-class mosquito detection
are available under `training/vision/configs/`:

| Model | Resolution | Config Path |
|-------|------------|-------------|
| YOLOv8n | 320 | `training/vision/configs/mosquito_yolov8n_320.yaml` |
| YOLOv8n | 416 | `training/vision/configs/mosquito_yolov8n_416.yaml` |
| YOLOv11n | 320 | `training/vision/configs/mosquito_yolov11n_320.yaml` |
| YOLOv11n | 416 | `training/vision/configs/mosquito_yolov11n_416.yaml` |

Each config includes:

- Dataset path placeholders (`/path/to/...`) to update before training.
- CPU-friendly hyperparameters tuned for long-running optimisation.
- Hooks into the augmentation module so the Ultralytics dataloader can import
  and instantiate the custom transforms.

## Usage

1. Install Ultralytics and ensure the repository is on `PYTHONPATH` so the
   augmentation module can be imported:

   ```bash
   pip install ultralytics
   export PYTHONPATH="$(pwd):$PYTHONPATH"
   ```

2. Update the dataset paths inside the chosen config to point at your mosquito
   image dataset.

3. Launch training with the desired preset, for example:

   ```bash
   yolo detect train --config training/vision/configs/mosquito_yolov8n_320.yaml
   ```

4. Adjust batch size, epochs, or augmentation probabilities directly within the
   YAML files to match your hardware constraints and dataset scale.

## Notes

- The configs default to CPU training (``device: cpu``) with conservative data
  loader parameters to avoid oversubscription.
- When running on GPU-capable hardware you can raise the batch size, enable AMP
  (``amp: true``), and tweak the augmentation probabilities for faster
  convergence.
