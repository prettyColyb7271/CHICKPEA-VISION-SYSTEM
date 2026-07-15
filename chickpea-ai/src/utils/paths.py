"""
Path configurations and constants for Chickpea AI project.
Defines all project directories and file paths.
"""

from pathlib import Path

# Project root (one level up from this file's parent's parent's parent)
# Structure: CHICKPEA PROJECT/chickpea-ai/src/utils/paths.py
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent

# Directories
HTML_DIR = BASE_DIR / "docs" / "html"
IMAGES_DIR = HTML_DIR / "images"
DATASET_RAW_DIR = BASE_DIR / "chickpea-ai" / "datasets" / "raw"
DATASET_PROCESSED_DIR = BASE_DIR / "chickpea-ai" / "datasets" / "processed"
REFERENCE_CAPTURE_DIR = DATASET_PROCESSED_DIR / "reference_captures"
RESULTS_DIR = BASE_DIR / "chickpea-ai" / "results"
FIGURES_DIR = BASE_DIR / "chickpea-ai" / "figures"

# Files
MANIFEST_PATH = DATASET_PROCESSED_DIR / "capture_manifest.csv"
WEB_TRAIN_LOG_PATH = DATASET_PROCESSED_DIR / "web_training_log.csv"

# Constants
PIXELS_PER_MM = 13
VALID_LABELS = ["Healthy", "Humidity", "Rocks", "Damaged", "Training"]


def ensure_processed_dir() -> None:
    """Create necessary directories for processed data."""
    DATASET_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
