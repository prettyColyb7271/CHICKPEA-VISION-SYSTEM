"""
Image utilities for processing, URL building, and reference ruler drawing.
"""

import base64
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .paths import (
    DATASET_RAW_DIR,
    FIGURES_DIR,
    HTML_DIR,
    IMAGES_DIR,
    PIXELS_PER_MM,
    RESULTS_DIR,
)


def draw_reference_ruler(img: np.ndarray) -> np.ndarray:
    """Draw a calibrated reference ruler on the image for scale reference."""
    temp_img = img.copy()
    height, width = temp_img.shape[:2]
    ruler_y = 40 if height > 60 else max(20, height // 3)
    black = (0, 0, 0)
    white = (245, 245, 245)

    # Draw ruler baseline
    cv2.line(temp_img, (0, ruler_y), (width, ruler_y), black, 3)
    cv2.line(temp_img, (0, ruler_y), (width, ruler_y), white, 1)

    # Draw tick marks and labels
    max_mm = int(width / PIXELS_PER_MM)
    for mm in range(max_mm + 1):
        x = int(mm * PIXELS_PER_MM)
        if mm % 10 == 0:
            cv2.line(temp_img, (x, ruler_y - 15), (x, ruler_y + 15), black, 3)
            cv2.line(temp_img, (x, ruler_y - 15), (x, ruler_y + 15), white, 1)
            if x < width - 30:
                cv2.putText(
                    temp_img,
                    f"{mm // 10}cm",
                    (x + 2, ruler_y - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    white,
                    1,
                    cv2.LINE_AA,
                )
        elif mm % 5 == 0:
            cv2.line(temp_img, (x, ruler_y - 8), (x, ruler_y + 8), black, 2)
            cv2.line(temp_img, (x, ruler_y - 8), (x, ruler_y + 8), white, 1)
        else:
            cv2.line(temp_img, (x, ruler_y - 4), (x, ruler_y + 4), black, 1)

    # Draw calibration text
    cv2.putText(
        temp_img,
        f"{PIXELS_PER_MM} px = 1 mm",
        (10, max(22, ruler_y - 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        white,
        1,
        cv2.LINE_AA,
    )
    return temp_img


def overlay_jpeg_data_url(jpg: bytes) -> Optional[str]:
    """Convert JPEG bytes to data URL with ruler overlay."""
    image = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None

    ruler_image = draw_reference_ruler(image)
    ok, encoded = cv2.imencode(".jpg", ruler_image)
    if not ok:
        return None

    payload = base64.b64encode(encoded).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def build_image_url_from_path(image_path: Optional[Path]) -> Optional[str]:
    """Build a web-accessible URL from a file path."""
    if not image_path or not image_path.exists():
        return None

    if IMAGES_DIR in image_path.parents:
        rel = image_path.relative_to(IMAGES_DIR).as_posix()
        return f"/images/{rel}"

    if DATASET_RAW_DIR in image_path.parents:
        class_name = image_path.parent.name
        filename = image_path.name
        return f"/api/dataset-image/{class_name}/{filename}"

    if RESULTS_DIR in image_path.parents:
        return f"/api/artifact/results/{image_path.name}"

    if FIGURES_DIR in image_path.parents:
        return f"/api/artifact/figures/{image_path.name}"

    return None


def image_url_from_read_path(read_path: str) -> Optional[str]:
    """Extract image URL from a read_path string (from CSV)."""
    if not read_path:
        return None
    normalized = read_path.replace("\\", "/")
    marker = "datasets/raw/"
    idx = normalized.lower().find(marker)
    if idx == -1:
        return None

    rel = normalized[idx + len(marker):]
    parts = rel.split("/")
    if len(parts) < 2:
        return None
    class_name = parts[0]
    file_name = parts[-1]
    return f"/api/dataset-image/{class_name}/{file_name}"
