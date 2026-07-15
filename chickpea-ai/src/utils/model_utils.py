"""
Model utilities for metrics computation, decision tree paths, and confusion matrix.
"""

from pathlib import Path
from typing import Dict, List, Optional

from .csv_utils import load_review_rows
from .image_utils import build_image_url_from_path
from .paths import FIGURES_DIR, RESULTS_DIR, VALID_LABELS


def canonical_model_name(model: str) -> str:
    """Normalize model name to canonical form."""
    model_name = (model or "").strip().lower()
    if model_name == "gemini":
        return "Gemini"
    return "ChatGPT"


def review_csv_path(model: str) -> Path:
    """Get the review CSV path for a model."""
    model_name = canonical_model_name(model).lower()
    if model_name == "gemini":
        return RESULTS_DIR / "review_test30_gemini.csv"
    return RESULTS_DIR / "review_detailed_chatgpt.csv"


def matrix_image_path(model: str) -> Optional[Path]:
    """Find confusion matrix image for a model."""
    candidates = []
    model_name = canonical_model_name(model).lower()
    if model_name == "gemini":
        candidates = [
            RESULTS_DIR / "confusion_matrix_gemini.png",
            RESULTS_DIR / "matriz_confusion_Gemini.png",
        ]
    else:
        candidates = [
            RESULTS_DIR / "confusion_matrix_chatgpt.png",
            RESULTS_DIR / "matriz_confusion_ChatGPT.png",
        ]

    for p in candidates:
        if p.exists():
            return p
    return None


def tree_image_path(model: str) -> Optional[Path]:
    """Find decision tree image for a model."""
    candidates = []
    model_name = canonical_model_name(model).lower()
    if model_name == "gemini":
        candidates = [
            FIGURES_DIR / "decision_tree_gemini.png",
            FIGURES_DIR / "arbol_garbanzos_Gemini.png",
        ]
    else:
        candidates = [
            FIGURES_DIR / "decision_tree_chatgpt.png",
            FIGURES_DIR / "arbol_garbanzos_ChatGPT.png",
        ]

    for p in candidates:
        if p.exists():
            return p
    return None


def compute_confusion_from_csv(model: str) -> Dict[str, Dict[str, int]]:
    """Build confusion matrix from review CSV."""
    matrix = {label: {inner: 0 for inner in VALID_LABELS} for label in VALID_LABELS}
    csv_path = review_csv_path(model)
    if not csv_path.exists():
        return matrix

    with csv_path.open("r", encoding="utf-8") as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            actual = row.get("Class", "")
            predicted = row.get("Predicted", "")
            if actual in matrix and predicted in matrix[actual]:
                matrix[actual][predicted] += 1

    return matrix


def aggregate_training_stats(matrix: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """Extract correct/incorrect/saved counts from confusion matrix."""
    total = 0
    correct = 0
    for actual, cols in matrix.items():
        for predicted, value in cols.items():
            total += value
            if actual == predicted:
                correct += value
    incorrect = max(total - correct, 0)
    return {
        "correct": correct,
        "incorrect": incorrect,
        "saved": total,
    }


def compute_metrics_from_confusion(matrix: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    """Compute accuracy and precision from confusion matrix."""
    total = 0
    correct = 0

    for actual in VALID_LABELS:
        for predicted in VALID_LABELS:
            value = int((matrix.get(actual, {}) or {}).get(predicted, 0) or 0)
            total += value
            if actual == predicted:
                correct += value

    precision_values: List[float] = []
    for label in VALID_LABELS:
        tp = int((matrix.get(label, {}) or {}).get(label, 0) or 0)
        fp = 0
        for actual in VALID_LABELS:
            if actual == label:
                continue
            fp += int((matrix.get(actual, {}) or {}).get(label, 0) or 0)
        denom = tp + fp
        if denom > 0:
            precision_values.append(tp / denom)

    accuracy = (correct / total) * 100 if total else 0.0
    precision = (sum(precision_values) / len(precision_values)) * 100 if precision_values else 0.0

    return {
        "accuracy": round(accuracy, 2),
        "precision": round(precision, 2),
        "total_samples": int(total),
    }


def infer_decision_parameters(model: str) -> List[str]:
    """Generate model-specific decision parameter descriptions."""
    model_name = canonical_model_name(model)
    base = [
        "Color mean and saturation thresholds are normalized before scoring.",
        "Texture descriptors penalize rocky and damaged samples.",
        "Scale reference (px/mm) is applied to geometric features.",
        "Decision confidence drops when blur and humidity features overlap.",
    ]
    if model_name == "Gemini":
        base.append("Gemini route enabled: using Gemini evaluation notebook output.")
    elif model_name == "ChatGPT":
        base.append("ChatGPT route enabled: using ChatGPT evaluation notebook output.")
    return base


def refresh_model_state(model: str) -> Dict[str, object]:
    """
    Refresh model state by recomputing confusion matrix and training stats.
    This is typically called when switching models in the UI.
    """
    model_name = canonical_model_name(model)
    confusion = compute_confusion_from_csv(model_name)
    training_stats = aggregate_training_stats(confusion)
    return {
        "model": model_name,
        "confusion_matrix": confusion,
        "training_stats": training_stats,
    }


def bootstrap_payload(model: str) -> Dict[str, object]:
    """
    Build the complete bootstrap payload for the web interface.
    Includes model state, metrics, confusion matrix, and image URLs.
    """
    model_name = canonical_model_name(model or "ChatGPT")
    refreshed = refresh_model_state(model_name)
    confusion = refreshed["confusion_matrix"]
    training_stats = refreshed["training_stats"]
    kpis = compute_metrics_from_confusion(confusion)
    matrix_path = matrix_image_path(model_name)
    tree_path = tree_image_path(model_name)

    # Import here to avoid circular dependency
    from .csv_utils import load_examples
    
    return {
        "model": model_name,
        "examples": load_examples(review_csv_path(model_name), limit=10),
        "metrics": {
            "decision_parameters": infer_decision_parameters(model_name),
            "accuracy": kpis["accuracy"],
            "precision": kpis["precision"],
            "total_samples": kpis["total_samples"],
        },
        "validation_assets": {
            "confusion_matrix_url": build_image_url_from_path(matrix_path) if matrix_path else None,
            "decision_tree_url": build_image_url_from_path(tree_path) if tree_path else None,
        },
        "confusion_matrix": confusion,
        "training_stats": training_stats,
    }
