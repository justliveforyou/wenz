# Mosquito Detection Pipeline

A modular project for training computer vision models that identify mosquito species and deploying them to low-power edge devices.

## Project goals

- Curate and maintain high-quality datasets of mosquito imagery for supervised learning.
- Train and evaluate detection models tailored to both laboratory and field conditions.
- Package lightweight inference services for Raspberry Pi–class hardware to enable real-time monitoring.

## Repository structure

```
├── training/
│   └── vision/         # Model training, experimentation, and evaluation assets
├── edge/
│   └── pi_app/         # Raspberry Pi application code and deployment assets
└── scripts/            # Project-wide helper scripts and automation entrypoints
```

## Setup overview

1. **Create a Python environment** – Use Python 3.10+ and create an isolated virtual environment (`python -m venv .venv` and `source .venv/bin/activate`).
2. **Install dependencies** – Once module requirements are published, install them with `pip install -r requirements.txt` in the project root. Edge-specific dependencies will live under `edge/pi_app/requirements.txt` when available.
3. **Prepare data storage** – Store datasets under `training/vision/data/` (to be created) or configure an external path via environment variables. Large raw datasets should remain outside of version control.
4. **Run project automation** – Upcoming helper scripts inside `scripts/` will orchestrate dataset downloads, model training, and deployment packaging as they are implemented.

## Roadmap

- [ ] [`scripts/download_dataset.py`](scripts/download_dataset.py) – Automate dataset acquisition and preprocessing from field collection sources.
- [ ] [`scripts/train_model.py`](scripts/train_model.py) – Standardize training runs and log metrics for comparison.
- [ ] [`scripts/package_pi_release.sh`](scripts/package_pi_release.sh) – Bundle the optimized edge inference stack for Raspberry Pi deployment.
- [ ] [`edge/pi_app/run_inference.py`](edge/pi_app/run_inference.py) – Entry point for the on-device detection loop.
- [ ] [`training/vision/notebooks/`](training/vision/notebooks/) – Jupyter notebooks for exploratory analysis and rapid prototyping.

As these components land, this README will expand with detailed usage instructions, configuration references, and operational playbooks.
