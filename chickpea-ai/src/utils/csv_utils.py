"""
CSV utilities for managing capture manifest, web training logs, and example loading.
"""

import csv
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .paths import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    MANIFEST_PATH,
    PIXELS_PER_MM,
    RESULTS_DIR,
    WEB_TRAIN_LOG_PATH,
    ensure_processed_dir,
)
from .image_utils import build_image_url_from_path, image_url_from_read_path


def timestamp() -> str:
    """Return current timestamp in ISO format."""
    return datetime.now().isoformat(timespec="seconds")


def ensure_capture_manifest_header() -> None:
    """Create capture manifest CSV file with header if it doesn't exist."""
    ensure_processed_dir()
    if MANIFEST_PATH.exists() and MANIFEST_PATH.stat().st_size > 0:
        return
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["timestamp", "key", "action", "label", "filename", "filepath", "pixels_per_mm"])


def ensure_web_training_log_header() -> None:
    """Create web training log CSV file with header if it doesn't exist."""
    ensure_processed_dir()
    if WEB_TRAIN_LOG_PATH.exists():
        return
    with WEB_TRAIN_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "model",
            "capture_index",
            "decision",
            "predicted",
            "actual",
            "image_path",
        ])


def append_web_training_log(model: str, capture_index: int, decision: str, predicted: str, actual: str, image_path: str) -> None:
    """Append a row to the web training log."""
    ensure_web_training_log_header()
    with WEB_TRAIN_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp(), model, capture_index, decision, predicted, actual, image_path])


def append_capture_manifest(key: str, action: str, label: str, filename: str, filepath: str) -> None:
    """Append a row to the capture manifest."""
    ensure_capture_manifest_header()
    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow([timestamp(), key, action, label, filename, filepath, PIXELS_PER_MM])


def load_review_rows(csv_path: Path, limit: int = 30) -> List[Dict[str, str]]:
    """Load review rows from a CSV file and shuffle them."""
    if not csv_path.exists():
        return []

    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return []

    random.shuffle(rows)
    return rows[:limit]


def parse_manifest_rows(limit: int = 30) -> List[Dict[str, str]]:
    """Parse capture manifest rows in reverse order (latest first)."""
    if not MANIFEST_PATH.exists():
        return []
    rows: List[Dict[str, str]] = []
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    rows.reverse()
    return rows[:limit]


def find_dataset_images(limit: int = 30) -> List[Path]:
    """Find image files in the raw dataset directory."""
    if not DATASET_RAW_DIR.exists():
        return []
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        files.extend(DATASET_RAW_DIR.rglob(ext))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def load_examples(review_csv_path: Path, limit: int = 10) -> List[Dict[str, str]]:
    """
    Load example images for display from review CSV and manifest.
    
    Priority:
    1. Random samples from review CSV (with detailed metrics)
    2. Recent captures from manifest
    3. Random dataset images
    """
    review_rows = load_review_rows(review_csv_path, limit=limit * 2)
    examples: List[Dict[str, str]] = []

    for row in review_rows:
        image_url = image_url_from_read_path(row.get("read_path", ""))
        if not image_url:
            continue
        examples.append({
            "filename": row.get("file_name", ""),
            "actual": row.get("Class", "-"),
            "predicted": row.get("Predicted", "-"),
            "status": row.get("Status", "sample").lower(),
            "image_url": image_url,
            "mean_xyz": [row.get("mean_x", "-"), row.get("mean_y", "-"), row.get("mean_z", "-")],
            "std_xyz": [row.get("std_x", "-"), row.get("std_y", "-"), row.get("std_z", "-")],
            "rms_xyz": [row.get("rms_x", "-"), row.get("rms_y", "-"), row.get("rms_z", "-")],
        })
        if len(examples) >= limit:
            return examples

    manifest_rows = parse_manifest_rows(limit=limit * 3)

    for row in manifest_rows:
        if row.get("action") != "image":
            continue

        file_path = row.get("filepath", "")
        image_path = Path(file_path) if file_path else Path("")
        image_url = build_image_url_from_path(image_path)
        if not image_url:
            continue

        label = row.get("label", "") or "Training"
        examples.append({
            "filename": row.get("filename", image_path.name),
            "actual": label,
            "predicted": label,
            "status": "success",
            "image_url": image_url,
        })

        if len(examples) >= limit:
            return examples

    for img_path in find_dataset_images(limit=limit):
        image_url = build_image_url_from_path(img_path)
        if not image_url:
            continue
        examples.append({
            "filename": img_path.name,
            "actual": img_path.parent.name,
            "predicted": "-",
            "status": "sample",
            "image_url": image_url,
        })
        if len(examples) >= limit:
            break

    return examples
