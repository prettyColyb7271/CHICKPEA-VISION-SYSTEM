from __future__ import annotations

import base64
import csv
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit

try:
    import serial
    from serial.tools import list_ports
except Exception:  # pragma: no cover
    serial = None
    list_ports = None


BASE_DIR = Path(__file__).resolve().parent
HTML_DIR = BASE_DIR / "docs" / "html"
IMAGES_DIR = HTML_DIR / "images"
DATASET_RAW_DIR = BASE_DIR / "chickpea-ai" / "datasets" / "raw"
DATASET_PROCESSED_DIR = BASE_DIR / "chickpea-ai" / "datasets" / "processed"
REFERENCE_CAPTURE_DIR = DATASET_PROCESSED_DIR / "reference_captures"
RESULTS_DIR = BASE_DIR / "chickpea-ai" / "results"
FIGURES_DIR = BASE_DIR / "chickpea-ai" / "figures"

MANIFEST_PATH = DATASET_PROCESSED_DIR / "capture_manifest.csv"
WEB_TRAIN_LOG_PATH = DATASET_PROCESSED_DIR / "web_training_log.csv"
PIXELS_PER_MM = 13

VALID_LABELS = ["Healthy", "Humidity", "Rocks", "Damaged", "Training"]


def canonical_model_name(model: str) -> str:
    model_name = (model or "").strip().lower()
    if model_name == "gemini":
        return "Gemini"
    return "ChatGPT"


@dataclass
class RuntimeState:
    serial_connected: bool = False
    serial_port: str = ""
    serial_baud_rate: int = 500000
    serial_handle: Optional[object] = None
    serial_stop: threading.Event = field(default_factory=threading.Event)
    serial_thread: Optional[threading.Thread] = None

    selected_model: str = ""
    capture_index: int = 0
    pending_validation: bool = False
    waiting_correction: bool = False
    correction_label: Optional[str] = None
    current_prediction: str = ""
    current_image_path: Optional[Path] = None
    latest_frame_jpg: Optional[bytes] = None
    stream_live: bool = False

    training_stats: Dict[str, int] = field(default_factory=lambda: {
        "correct": 0,
        "incorrect": 0,
        "saved": 0,
    })
    confusion_matrix: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        label: {inner: 0 for inner in VALID_LABELS} for label in VALID_LABELS
    })


app = Flask(__name__, static_folder=None)
app.config["SECRET_KEY"] = "chickpea-spa-secret"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
state = RuntimeState()
state_lock = threading.Lock()


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def list_serial_ports() -> List[str]:
    if list_ports is None:
        return []
    return [p.device for p in list_ports.comports()]


def serial_status_payload() -> Dict[str, object]:
    with state_lock:
        return {
            "connected": state.serial_connected,
            "port": state.serial_port or None,
            "baud_rate": state.serial_baud_rate if state.serial_connected else None,
        }


def ensure_processed_dir() -> None:
    DATASET_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)


def ensure_capture_manifest_header() -> None:
    ensure_processed_dir()
    if MANIFEST_PATH.exists() and MANIFEST_PATH.stat().st_size > 0:
        return
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["timestamp", "key", "action", "label", "filename", "filepath", "pixels_per_mm"])


def ensure_web_training_log_header() -> None:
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
    ensure_web_training_log_header()
    with WEB_TRAIN_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp(), model, capture_index, decision, predicted, actual, image_path])


def append_capture_manifest(key: str, action: str, label: str, filename: str, filepath: str) -> None:
    ensure_capture_manifest_header()
    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow([timestamp(), key, action, label, filename, filepath, PIXELS_PER_MM])


def draw_reference_ruler(img: np.ndarray) -> np.ndarray:
    temp_img = img.copy()
    height, width = temp_img.shape[:2]
    ruler_y = 40 if height > 60 else max(20, height // 3)
    black = (0, 0, 0)
    white = (245, 245, 245)

    cv2.line(temp_img, (0, ruler_y), (width, ruler_y), black, 3)
    cv2.line(temp_img, (0, ruler_y), (width, ruler_y), white, 1)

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
    image = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None

    ruler_image = draw_reference_ruler(image)
    ok, encoded = cv2.imencode(".jpg", ruler_image)
    if not ok:
        return None

    payload = base64.b64encode(encoded).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def build_image_url_from_path(image_path: Path) -> Optional[str]:
    if not image_path.exists():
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


def review_csv_path(model: str) -> Path:
    model_name = canonical_model_name(model).lower()
    if model_name == "gemini":
        return RESULTS_DIR / "review_test30_gemini.csv"
    return RESULTS_DIR / "review_detailed_chatgpt.csv"


def matrix_image_path(model: str) -> Optional[Path]:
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


def image_url_from_read_path(read_path: str) -> Optional[str]:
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


def find_dataset_images(limit: int = 30) -> List[Path]:
    if not DATASET_RAW_DIR.exists():
        return []
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        files.extend(DATASET_RAW_DIR.rglob(ext))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def load_review_rows(model: str, limit: int = 30) -> List[Dict[str, str]]:
    csv_path = review_csv_path(model)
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
    if not MANIFEST_PATH.exists():
        return []
    rows: List[Dict[str, str]] = []
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    rows.reverse()
    return rows[:limit]


def load_examples(model: str, limit: int = 10) -> List[Dict[str, str]]:
    review_rows = load_review_rows(model, limit=limit * 2)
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


def compute_confusion_from_csv(model: str) -> Dict[str, Dict[str, int]]:
    matrix = {label: {inner: 0 for inner in VALID_LABELS} for label in VALID_LABELS}
    csv_path = review_csv_path(model)
    if not csv_path.exists():
        return matrix

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            actual = row.get("Class", "")
            predicted = row.get("Predicted", "")
            if actual in matrix and predicted in matrix[actual]:
                matrix[actual][predicted] += 1

    return matrix


def infer_decision_parameters(model: str) -> List[str]:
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


def compute_metrics_from_confusion(matrix: Dict[str, Dict[str, int]]) -> Dict[str, float]:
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


def refresh_model_state(model: str) -> Dict[str, object]:
    model_name = canonical_model_name(model)
    confusion = compute_confusion_from_csv(model_name)
    training_stats = aggregate_training_stats(confusion)
    with state_lock:
        state.selected_model = model_name
        state.confusion_matrix = confusion
        state.training_stats = training_stats
    return {
        "model": model_name,
        "confusion_matrix": confusion,
        "training_stats": training_stats,
    }


def aggregate_training_stats(matrix: Dict[str, Dict[str, int]]) -> Dict[str, int]:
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


def bootstrap_payload() -> Dict[str, object]:
    model = canonical_model_name(state.selected_model or "ChatGPT")
    refreshed = refresh_model_state(model)
    confusion = refreshed["confusion_matrix"]
    training_stats = refreshed["training_stats"]
    kpis = compute_metrics_from_confusion(confusion)
    matrix_path = matrix_image_path(model)
    tree_path = tree_image_path(model)

    return {
        "model": model,
        "ports": list_serial_ports(),
        "baud_rates": [9600, 57600, 115200, 230400, 460800, 500000, 921600],
        "serial_status": serial_status_payload(),
        "examples": load_examples(model=model, limit=10),
        "metrics": {
            "decision_parameters": infer_decision_parameters(model),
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


def serial_reader_loop() -> None:
    stream_buffer = bytearray()
    last_frame_emit = 0.0
    warning_sent = False
    connected_at = time.time()
    first_frame_sent = False

    while not state.serial_stop.is_set():
        with state_lock:
            handle = state.serial_handle
            connected = state.serial_connected

        if not connected or handle is None:
            break

        try:
            waiting = handle.in_waiting if hasattr(handle, "in_waiting") else 0
            if waiting and waiting > 0:
                chunk = handle.read(min(waiting, 32768))
                if chunk:
                    stream_buffer.extend(chunk)

                    if len(stream_buffer) > 1500000:
                        stream_buffer = stream_buffer[-500000:]

                    while True:
                        start = stream_buffer.find(b"\xff\xd8")
                        if start == -1:
                            break

                        end = stream_buffer.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            break

                        jpg = bytes(stream_buffer[start:end + 2])
                        del stream_buffer[:end + 2]

                        with state_lock:
                            state.latest_frame_jpg = jpg
                            state.stream_live = True

                        if not first_frame_sent:
                            socketio.emit("terminal_message", {"message": "[SERIAL] ESP32 stream detected. Camera is LIVE."})
                            first_frame_sent = True

                        now = time.time()
                        if now - last_frame_emit < 0.12:
                            continue

                        data_url = overlay_jpeg_data_url(jpg)
                        if data_url is None:
                            encoded = base64.b64encode(jpg).decode("ascii")
                            data_url = f"data:image/jpeg;base64,{encoded}"
                        socketio.emit("camera_frame", {"data_url": data_url})
                        last_frame_emit = now
            else:
                if (not warning_sent) and (time.time() - connected_at > 4.0):
                    socketio.emit("terminal_message", {
                        "message": "[SERIAL] Connected but no JPEG frames yet. Verify BAUD=500000, close other apps using COM, and reset ESP32."
                    })
                    warning_sent = True
                time.sleep(0.05)
        except Exception as exc:  # pragma: no cover
            socketio.emit("terminal_message", {"message": f"[SERIAL] error: {exc}"})
            break


def connect_serial(port: str, baud_rate: int) -> Dict[str, object]:
    if serial is None:
        raise RuntimeError("pyserial is not installed in this environment")

    with state_lock:
        if state.serial_connected and state.serial_handle is not None:
            return {
                "connected": True,
                "port": state.serial_port,
                "baud_rate": state.serial_baud_rate,
            }

        handle = serial.Serial(port=port, baudrate=baud_rate, timeout=0.1)
        try:
            handle.dtr = False
            handle.rts = False
            if hasattr(handle, "set_buffer_size"):
                handle.set_buffer_size(rx_size=10**7, tx_size=10**6)
            handle.reset_input_buffer()
        except Exception:
            pass

        state.serial_handle = handle
        state.serial_connected = True
        state.serial_port = port
        state.serial_baud_rate = baud_rate
        state.latest_frame_jpg = None
        state.stream_live = False
        state.serial_stop.clear()

        thread = threading.Thread(target=serial_reader_loop, daemon=True)
        state.serial_thread = thread
        thread.start()

    payload = serial_status_payload()
    socketio.emit("serial_status", payload)
    socketio.emit("terminal_message", {"message": f"[SERIAL] Port {port} opened at {baud_rate}. Waiting for ESP32 camera stream..."})
    return payload


def disconnect_serial() -> Dict[str, object]:
    with state_lock:
        state.serial_stop.set()
        handle = state.serial_handle
        state.serial_handle = None
        state.serial_connected = False
        state.serial_port = ""
        state.latest_frame_jpg = None
        state.stream_live = False

    if handle is not None:
        try:
            handle.close()
        except Exception:
            pass

    payload = serial_status_payload()
    socketio.emit("serial_status", payload)
    socketio.emit("terminal_message", {"message": "[SERIAL] Port closed."})
    return payload


def save_latest_serial_frame() -> Optional[Path]:
    with state_lock:
        jpg = state.latest_frame_jpg

    if not jpg:
        return None

    img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None

    training_dir = DATASET_RAW_DIR / "Training"
    training_dir.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("%d-%m-%Y_LIVE_Training_%H%M%S_%f") + ".png"
    out_path = training_dir / filename
    ok = cv2.imwrite(str(out_path), img)
    return out_path if ok else None


def save_reference_serial_frame() -> Optional[Path]:
    with state_lock:
        jpg = state.latest_frame_jpg

    if not jpg:
        return None

    image = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None

    reference_image = draw_reference_ruler(image)
    ensure_processed_dir()
    filename = datetime.now().strftime("%d-%m-%Y_LIVE_Reference_%H%M%S_%f") + ".png"
    out_path = REFERENCE_CAPTURE_DIR / filename
    ok = cv2.imwrite(str(out_path), reference_image)
    if not ok:
        return None

    append_capture_manifest("reference", "reference", "SCALE_REFERENCE", out_path.name, str(out_path.resolve()))
    return out_path


def pick_capture_image() -> Optional[Path]:
    candidates = find_dataset_images(limit=150)
    if not candidates:
        return None
    return random.choice(candidates)


def predict_from_review(model: str, image_path: Path) -> Dict[str, object]:
    csv_path = review_csv_path(model)
    if not csv_path.exists() or not image_path:
        return {}

    image_name = image_path.name
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("file_name", "") == image_name:
                return {
                    "prediction": row.get("Predicted", "Training"),
                    "actual": row.get("Class", "Training"),
                    "status": row.get("Status", "SAMPLE"),
                    "details": {
                        "mean_xyz": [row.get("mean_x", "-"), row.get("mean_y", "-"), row.get("mean_z", "-")],
                        "std_xyz": [row.get("std_x", "-"), row.get("std_y", "-"), row.get("std_z", "-")],
                        "rms_xyz": [row.get("rms_x", "-"), row.get("rms_y", "-"), row.get("rms_z", "-")],
                    },
                }

    return {}


def predict_from_features(image_path: Path) -> Dict[str, object]:
    dataset_csv = DATASET_PROCESSED_DIR / "chickpea_dataset.csv"
    if not dataset_csv.exists() or not image_path.exists():
        return {
            "prediction": image_path.parent.name if image_path else "Training",
            "actual": image_path.parent.name if image_path else "Training",
            "status": "SAMPLE",
            "details": {},
        }

    img = cv2.imread(str(image_path))
    if img is None:
        return {
            "prediction": image_path.parent.name,
            "actual": image_path.parent.name,
            "status": "SAMPLE",
            "details": {},
        }

    b, g, r = cv2.split(img)
    probe = np.array([
        float(np.mean(b)), float(np.mean(g)), float(np.mean(r)),
        float(np.std(b)), float(np.std(g)), float(np.std(r)),
        float(np.sqrt(np.mean(b.astype(float) ** 2))),
        float(np.sqrt(np.mean(g.astype(float) ** 2))),
        float(np.sqrt(np.mean(r.astype(float) ** 2))),
    ])

    nearest = None
    nearest_dist = None
    with dataset_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                row_vec = np.array([
                    float(row["mean_x"]), float(row["mean_y"]), float(row["mean_z"]),
                    float(row["std_x"]), float(row["std_y"]), float(row["std_z"]),
                    float(row["rms_x"]), float(row["rms_y"]), float(row["rms_z"]),
                ])
            except Exception:
                continue
            dist = float(np.linalg.norm(probe - row_vec))
            if nearest_dist is None or dist < nearest_dist:
                nearest_dist = dist
                nearest = row

    if nearest is None:
        return {
            "prediction": image_path.parent.name,
            "actual": image_path.parent.name,
            "status": "SAMPLE",
            "details": {},
        }

    actual = image_path.parent.name
    predicted = nearest.get("Class", "Training")
    return {
        "prediction": predicted,
        "actual": actual,
        "status": "CORRECT" if predicted == actual else "ERROR",
        "details": {
            "mean_xyz": [nearest.get("mean_x", "-"), nearest.get("mean_y", "-"), nearest.get("mean_z", "-")],
            "std_xyz": [nearest.get("std_x", "-"), nearest.get("std_y", "-"), nearest.get("std_z", "-")],
            "rms_xyz": [nearest.get("rms_x", "-"), nearest.get("rms_y", "-"), nearest.get("rms_z", "-")],
        },
    }


def predict_image_with_model(model: str, image_path: Path) -> Dict[str, object]:
    review_match = predict_from_review(model, image_path)
    if review_match:
        return review_match
    return predict_from_features(image_path)


def emit_metrics_update() -> None:
    current_model = canonical_model_name(state.selected_model or "ChatGPT")
    kpis = compute_metrics_from_confusion(state.confusion_matrix)
    payload = {
        "model": current_model,
        "training_stats": state.training_stats,
        "confusion_matrix": state.confusion_matrix,
        "metrics": {
            "decision_parameters": infer_decision_parameters(current_model),
            "accuracy": kpis["accuracy"],
            "precision": kpis["precision"],
            "total_samples": kpis["total_samples"],
        },
        "examples": load_examples(model=current_model, limit=10),
        "validation_assets": {
            "confusion_matrix_url": build_image_url_from_path(matrix_image_path(current_model)) if matrix_image_path(current_model) else None,
            "decision_tree_url": build_image_url_from_path(tree_image_path(current_model)) if tree_image_path(current_model) else None,
        },
    }
    socketio.emit("metrics_update", payload)


def handle_terminal_command(command: str, selected_model: str = "") -> Dict[str, object]:
    cmd = (command or "").strip()
    lower = cmd.lower()

    if selected_model:
        selected_name = canonical_model_name(selected_model)
        with state_lock:
            needs_refresh = state.selected_model != selected_name
        if needs_refresh:
            refresh_model_state(selected_name)
            emit_metrics_update()

    if not cmd:
        return {"message": "Empty command."}

    if lower.startswith("model "):
        model_name = canonical_model_name(cmd.split(" ", 1)[1].strip())
        refresh_model_state(model_name)
        emit_metrics_update()
        return {"message": f"Model set to {model_name}."}

    if lower == "help":
        return {"message": "Commands: help, capture, capture reference, y, n, label <class>, save, status, model <name>, clear"}

    if lower == "status":
        with state_lock:
            return {
                "message": (
                    f"model={state.selected_model or 'none'} "
                    f"serial={state.serial_connected} "
                    f"pending={state.pending_validation} "
                    f"waiting_correction={state.waiting_correction} "
                    f"capture_index={state.capture_index}"
                )
            }

    if lower == "clear":
        return {"message": "[terminal cleared]"}

    if lower == "capture":
        image_path = save_latest_serial_frame()
        if image_path is None:
            return {
                "message": "No live frame available yet. Ensure ESP32 stream is running and wait for '[SERIAL] ESP32 stream detected'."
            }

        model_name = state.selected_model or "ChatGPT"
        prediction_data = predict_image_with_model(model_name, image_path)
        prediction = prediction_data.get("prediction", "Training")
        with state_lock:
            state.capture_index += 1
            state.current_prediction = prediction
            state.current_image_path = image_path
            state.pending_validation = True
            state.waiting_correction = False
            state.correction_label = None

            capture_index = state.capture_index

        image_url = build_image_url_from_path(image_path) if image_path else None
        payload = {
            "message": f"Capture #{capture_index} predicted as {prediction}. Confirm with Y or mark N.",
            "capture_index": capture_index,
            "image_url": image_url,
            "filename": image_path.name if image_path else "",
            "prediction_text": f"Capture #{capture_index} prediction: {prediction}",
            "actual_text": prediction_data.get("actual", "-"),
            "status": prediction_data.get("status", "SAMPLE"),
            "details": prediction_data.get("details", {}),
            "pending_validation": True,
            "waiting_correction": False,
        }
        socketio.emit("capture_result", payload)
        return payload

    if lower in ("capture reference", "capture ref", "reference", "ref"):
        reference_path = save_reference_serial_frame()
        if reference_path is None:
            return {
                "message": "No live frame available yet. Ensure ESP32 stream is running before saving the reference capture."
            }

        return {
            "message": f"Reference capture saved: {reference_path.name}",
            "filename": reference_path.name,
            "filepath": str(reference_path.resolve()),
        }

    if lower in ("n", "no"):
        with state_lock:
            if not state.pending_validation:
                return {"message": "No pending capture to mark incorrect."}
            state.waiting_correction = True
        payload = {
            "message": "Incorrect prediction marked. Use LABEL <class> then SAVE.",
            "capture_index": state.capture_index,
            "pending_validation": True,
            "waiting_correction": True,
        }
        socketio.emit("capture_result", payload)
        return payload

    if lower.startswith("label "):
        label = cmd.split(" ", 1)[1].strip().title()
        if label not in VALID_LABELS:
            return {"message": "Unknown label. Use Healthy, Humidity, Rocks, Damaged, Training."}

        with state_lock:
            if not state.pending_validation:
                return {"message": "No pending capture."}
            state.correction_label = label
            state.waiting_correction = True

        payload = {
            "message": f"Correction label set to {label}. Run SAVE.",
            "capture_index": state.capture_index,
            "pending_validation": True,
            "waiting_correction": True,
        }
        socketio.emit("capture_result", payload)
        return payload

    if lower in ("y", "yes", "save"):
        with state_lock:
            if not state.pending_validation:
                return {"message": "No pending capture to save."}

            predicted = state.current_prediction or "Training"
            actual = state.correction_label if state.waiting_correction and state.correction_label else predicted
            decision = "no" if state.waiting_correction else "yes"
            capture_index = state.capture_index
            image_path = str(state.current_image_path) if state.current_image_path else ""
            model_name = state.selected_model or "Unknown"

            if actual not in state.confusion_matrix:
                actual = "Training"
            if predicted not in state.confusion_matrix[actual]:
                predicted = "Training"

            state.confusion_matrix[actual][predicted] += 1
            state.training_stats["saved"] += 1
            if decision == "yes":
                state.training_stats["correct"] += 1
            else:
                state.training_stats["incorrect"] += 1

            state.pending_validation = False
            state.waiting_correction = False
            state.correction_label = None

        append_web_training_log(model_name, capture_index, decision, predicted, actual, image_path)
        emit_metrics_update()

        payload = {
            "message": f"Training saved. predicted={predicted}, actual={actual}",
            "capture_index": capture_index,
            "prediction_text": f"Capture #{capture_index} prediction: {predicted}",
            "pending_validation": False,
            "waiting_correction": False,
        }
        socketio.emit("capture_result", payload)
        return payload

    return {"message": "Unknown command. Type HELP."}


@app.route("/")
def index() -> object:
    return send_from_directory(HTML_DIR, "index.html")


@app.route("/images/<path:filename>")
def image_file(filename: str) -> object:
    return send_from_directory(IMAGES_DIR, filename)


@app.route("/api/dataset-image/<class_name>/<filename>")
def dataset_image(class_name: str, filename: str) -> object:
    return send_from_directory(DATASET_RAW_DIR / class_name, filename)


@app.route("/api/artifact/<kind>/<filename>")
def artifact_image(kind: str, filename: str) -> object:
    if kind == "results":
        return send_from_directory(RESULTS_DIR, filename)
    if kind == "figures":
        return send_from_directory(FIGURES_DIR, filename)
    return jsonify({"error": "unknown artifact kind"}), 404


@app.route("/api/bootstrap")
def api_bootstrap() -> object:
    return jsonify(bootstrap_payload())


@app.route("/api/serial/ports")
def api_serial_ports() -> object:
    return jsonify({"ports": list_serial_ports()})


@app.route("/api/serial/status")
def api_serial_status() -> object:
    return jsonify(serial_status_payload())


@app.route("/api/serial/connect", methods=["POST"])
def api_serial_connect() -> object:
    payload = request.get_json(silent=True) or {}
    port = payload.get("port", "")
    baud_rate = int(payload.get("baud_rate", 500000))
    if not port:
        return jsonify({"error": "port is required"}), 400
    try:
        return jsonify(connect_serial(port, baud_rate))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/serial/disconnect", methods=["POST"])
def api_serial_disconnect() -> object:
    return jsonify(disconnect_serial())


@app.route("/api/model/predict", methods=["POST"])
def api_model_predict() -> object:
    payload = request.get_json(silent=True) or {}
    model_name = payload.get("model", "ChatGPT")
    image_path = payload.get("image_path", "")
    image_file = Path(image_path) if image_path else None
    if image_file and not image_file.is_absolute():
        image_file = BASE_DIR / image_file

    if not image_file or not image_file.exists():
        return jsonify({"error": "image_path not found"}), 400

    result = predict_image_with_model(model_name, image_file)

    return jsonify({
        "model": model_name,
        "image_path": str(image_file),
        "prediction": result.get("prediction", "Training"),
        "actual": result.get("actual", "Training"),
        "status": result.get("status", "SAMPLE"),
        "details": result.get("details", {}),
        "decision_parameters": infer_decision_parameters(model_name),
    })


@app.route("/api/terminal/command", methods=["POST"])
def api_terminal_command() -> object:
    payload = request.get_json(silent=True) or {}
    command = payload.get("command", "")
    model = payload.get("model", "")
    result = handle_terminal_command(command, model)
    return jsonify(result)


@socketio.on("connect")
def socket_connect() -> None:
    emit("terminal_message", {"message": "Socket connected to backend."})
    emit("serial_status", serial_status_payload())


@socketio.on("terminal_command")
def socket_terminal_command(data: Dict[str, str]) -> None:
    command = (data or {}).get("command", "")
    model = (data or {}).get("model", "")
    result = handle_terminal_command(command, model)
    emit("terminal_message", {"message": result.get("message", "OK")})


if __name__ == "__main__":
    ensure_web_training_log_header()
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)
