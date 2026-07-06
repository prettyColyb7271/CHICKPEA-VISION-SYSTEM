# Chickpea AI

Python workflow for chickpea image dataset capture, preprocessing, and model evaluation.

## Folders

- `notebooks/`: experiment notebooks.
- `src/capture/`: data capture from ESP32 stream.
- `src/dataset/`: dataset preparation scripts.
- `src/training/`: training and evaluation scripts.
- `src/utils/`: utility functions and metrics.
- `datasets/raw/`: class folders with original images.
- `datasets/processed/`: generated CSV/features.
- `models/`: exported models.
- `results/`: metrics and evaluation artifacts.
- `figures/`: plots and diagrams.

## Installation

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

## Main Script

```bash
python src/capture/capture_dataset.py
```

The script now uses project-relative paths, so it can run on another machine after cloning.
