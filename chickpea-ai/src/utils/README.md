# Chickpea AI Utils

Shared utilities module for Chickpea Classification project. Used by both the Flask web application (`app.py`) and Jupyter notebooks.

## Structure

### `paths.py`
Central configuration for all project directories and constants.

**Exports:**
- `BASE_DIR` — Project root directory
- `DATASET_RAW_DIR` — Raw dataset images (Healthy, Humidity, Rocks, Damaged, Training folders)
- `DATASET_PROCESSED_DIR` — Processed data and logs
- `RESULTS_DIR` — CSV results from model evaluation
- `FIGURES_DIR` — Generated decision tree and analysis plots
- `MANIFEST_PATH` — Capture manifest CSV (web UI captures)
- `WEB_TRAIN_LOG_PATH` — Web training event log
- `VALID_LABELS` — List of valid chickpea classes
- `PIXELS_PER_MM` — Scale calibration constant

### `image_utils.py`
Image processing and URL building for web display.

**Key Functions:**
- `draw_reference_ruler(img)` — Add calibrated scale reference to images
- `overlay_jpeg_data_url(jpg)` — Convert JPEG bytes to data URL with ruler
- `build_image_url_from_path(path)` — Build web-accessible URLs from file paths
- `image_url_from_read_path(read_path)` — Extract URLs from CSV read_path strings

### `csv_utils.py`
CSV file management for manifests, logs, and example loading.

**Key Functions:**
- `ensure_capture_manifest_header()` — Initialize capture manifest file
- `ensure_web_training_log_header()` — Initialize training log file
- `append_capture_manifest(...)` — Record a captured image
- `append_web_training_log(...)` — Record a training decision
- `load_review_rows(csv_path)` — Load and shuffle review CSV samples
- `load_examples(csv_path)` — Build example image gallery for web UI
- `find_dataset_images()` — List all raw dataset images

### `model_utils.py`
Model metrics computation and confusion matrix management.

**Key Functions:**
- `canonical_model_name(model)` — Normalize model names (Gemini/ChatGPT)
- `review_csv_path(model)` — Get review CSV path for a model
- `compute_confusion_from_csv(model)` — Build confusion matrix from results
- `compute_metrics_from_confusion(matrix)` — Calculate accuracy/precision
- `aggregate_training_stats(matrix)` — Extract correct/incorrect/saved counts
- `infer_decision_parameters(model)` — Generate model-specific descriptions
- `refresh_model_state(model)` — Recompute model metrics
- `bootstrap_payload(model)` — Build complete web UI bootstrap data
- `matrix_image_path(model)` — Find confusion matrix PNG
- `tree_image_path(model)` — Find decision tree PNG

## Usage in app.py

```python
import sys
sys.path.insert(0, str(BASE_DIR / "chickpea-ai"))

from src.utils import (
    canonical_model_name,
    bootstrap_payload,
    append_web_training_log,
    build_image_url_from_path,
)
```

## Usage in Notebooks

```python
import sys
sys.path.insert(0, "/path/to/CHICKPEA PROJECT/chickpea-ai")

from src.utils import DATASET_PROCESSED_DIR, RESULTS_DIR, VALID_LABELS
```

## File Locations

All paths are relative to project root. Ensure the following directory structure exists:

```
CHICKPEA PROJECT/
├── app.py                          (uses utils via sys.path)
├── chickpea-ai/
│   ├── src/
│   │   └── utils/                  (this module)
│   │       ├── __init__.py
│   │       ├── paths.py
│   │       ├── image_utils.py
│   │       ├── csv_utils.py
│   │       ├── model_utils.py
│   │       └── README.md
│   ├── datasets/
│   │   ├── raw/                    (Healthy/, Humidity/, Rocks/, Damaged/, Training/)
│   │   └── processed/              (capture_manifest.csv, web_training_log.csv)
│   ├── results/                    (review_*.csv, metrics_*.txt)
│   ├── figures/                    (decision_tree_*.png)
│   └── notebooks/                  (01_complete_code.ipynb, 02_code_explained.ipynb)
├── docs/
│   └── html/
│       ├── index.html
│       └── images/
```
