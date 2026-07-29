"""
Chickpea AI Utils
=================
Shared utilities for model training, feature extraction, and validation.
Used by both the Flask web app (app.py) and Jupyter notebooks.
"""

from .csv_utils import (
    append_capture_manifest,
    append_web_training_log,
    ensure_capture_manifest_header,
    ensure_web_training_log_header,
    find_dataset_images,
    load_examples,
    load_review_rows,
    parse_manifest_rows,
)
from .image_utils import (
    build_image_url_from_path,
    draw_reference_ruler,
    image_url_from_read_path,
    overlay_jpeg_data_url,
)
from .model_utils import (
    aggregate_training_stats,
    bootstrap_payload,
    canonical_model_name,
    compute_confusion_from_csv,
    compute_metrics_from_confusion,
    infer_decision_parameters,
    matrix_image_path,
    refresh_model_state,
    review_csv_path,
    tree_image_path,
)
from .paths import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    FIGURES_DIR,
    HTML_DIR,
    IMAGES_DIR,
    MANIFEST_PATH,
    PIXELS_PER_MM,
    REFERENCE_CAPTURE_DIR,
    RESULTS_DIR,
    VALID_LABELS,
    WEB_TRAIN_LOG_PATH,
    ensure_processed_dir,
)

__all__ = [
    # paths
    "HTML_DIR",
    "IMAGES_DIR",
    "DATASET_RAW_DIR",
    "DATASET_PROCESSED_DIR",
    "REFERENCE_CAPTURE_DIR",
    "RESULTS_DIR",
    "FIGURES_DIR",
    "MANIFEST_PATH",
    "WEB_TRAIN_LOG_PATH",
    "PIXELS_PER_MM",
    "VALID_LABELS",
    "ensure_processed_dir",
    # csv_utils
    "append_capture_manifest",
    "append_web_training_log",
    "ensure_capture_manifest_header",
    "ensure_web_training_log_header",
    "load_examples",
    "load_review_rows",
    "parse_manifest_rows",
    "find_dataset_images",
    # image_utils
    "build_image_url_from_path",
    "draw_reference_ruler",
    "image_url_from_read_path",
    "overlay_jpeg_data_url",
    # model_utils
    "aggregate_training_stats",
    "bootstrap_payload",
    "canonical_model_name",
    "compute_confusion_from_csv",
    "compute_metrics_from_confusion",
    "infer_decision_parameters",
    "matrix_image_path",
    "refresh_model_state",
    "review_csv_path",
    "tree_image_path",
]
