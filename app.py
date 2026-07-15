from __future__ import annotations

import base64
import copy
import csv
import logging
import random
import sys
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

# Configure logging early
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout,
                    format='[%(levelname)s] %(name)s: %(message)s')

# Add chickpea-ai/src to path for utils imports
_BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BASE_DIR / "chickpea-ai" / "src"))

# Import from shared utils module
from utils import (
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
    aggregate_training_stats,
    append_capture_manifest,
    append_web_training_log,
    bootstrap_payload,
    build_image_url_from_path,
    canonical_model_name,
    compute_confusion_from_csv,
    compute_metrics_from_confusion,
    draw_reference_ruler,
    ensure_capture_manifest_header,
    ensure_processed_dir,
    ensure_web_training_log_header,
    image_url_from_read_path,
    infer_decision_parameters,
    load_examples,
    matrix_image_path,
    overlay_jpeg_data_url,
    parse_manifest_rows,
    refresh_model_state,
    review_csv_path,
    tree_image_path,
)

try:
    import serial
    from serial.tools import list_ports
except Exception:  # pragma: no cover
    serial = None
    list_ports = None

BASE_DIR = _BASE_DIR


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

# Initialize Socket.IO with threading for Flask.run()
socketio = SocketIO(app, cors_allowed_origins="*", logger=True, engineio_logger=True, async_mode="threading")
state = RuntimeState()
state_lock = threading.RLock()  # Use RLock to allow recursive lock acquisition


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


def timestamp() -> str:
    """Get current timestamp in ISO format."""
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


def refresh_model_state(model: str) -> Dict[str, object]:
    """Update app state with model confusion matrix and training stats."""
    model_name = canonical_model_name(model)
    confusion = compute_confusion_from_csv(model_name)
    training_stats = aggregate_training_stats(confusion)
    print(f"[DEBUG] refresh_model_state called with model={model}, canonical={model_name}")
    print(f"[DEBUG] confusion_matrix keys: {list(confusion.keys())}")
    accuracy = sum(confusion[cls][cls] for cls in confusion) / sum(confusion[cls][pred] for cls in confusion for pred in confusion[cls]) * 100
    print(f"[DEBUG] calculated accuracy: {accuracy:.2f}%")
    with state_lock:
        state.selected_model = model_name
        state.confusion_matrix = confusion
        state.training_stats = training_stats
    return {
        "model": model_name,
        "confusion_matrix": confusion,
        "training_stats": training_stats,
    }


def app_bootstrap_payload() -> Dict[str, object]:
    """Build bootstrap payload with app-specific data (serial ports, baud rates)."""
    return {
        "model": state.selected_model or "ChatGPT",
        "ports": list_serial_ports(),
        "baud_rates": [500000, 9600, 57600, 115200, 230400, 460800, 921600],
        "serial_status": serial_status_payload(),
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
    with state_lock:
        current_model = canonical_model_name(state.selected_model or "ChatGPT")
        confusion_matrix = copy.deepcopy(state.confusion_matrix)
        training_stats = copy.deepcopy(state.training_stats)
    
    kpis = compute_metrics_from_confusion(confusion_matrix)
    print(f"[DEBUG] emit_metrics_update: current_model={current_model}, accuracy={kpis['accuracy']:.2f}%")
    payload = {
        "model": current_model,
        "training_stats": training_stats,
        "confusion_matrix": confusion_matrix,
        "metrics": {
            "decision_parameters": infer_decision_parameters(current_model),
            "accuracy": kpis["accuracy"],
            "precision": kpis["precision"],
            "total_samples": kpis["total_samples"],
        },
        "examples": load_examples(review_csv_path(current_model), limit=10),
        "validation_assets": {
            "confusion_matrix_url": build_image_url_from_path(matrix_image_path(current_model)) if matrix_image_path(current_model) else None,
            "decision_tree_url": build_image_url_from_path(tree_image_path(current_model)) if tree_image_path(current_model) else None,
        },
    }
    socketio.emit("metrics_update", payload, to=None)
    print(f"[DEBUG] metrics_update emitted")


def compute_metrics_response() -> Dict[str, object]:
    """Build metrics response for API responses"""
    with state_lock:
        current_model = canonical_model_name(state.selected_model or "ChatGPT")
        confusion_matrix = copy.deepcopy(state.confusion_matrix)
        training_stats = copy.deepcopy(state.training_stats)
    
    kpis = compute_metrics_from_confusion(confusion_matrix)
    print(f"[DEBUG] compute_metrics_response: current_model={current_model}, accuracy={kpis['accuracy']:.2f}%")
    
    return {
        "model": current_model,
        "training_stats": training_stats,
        "confusion_matrix": confusion_matrix,
        "metrics": {
            "accuracy": kpis["accuracy"],
            "precision": kpis["precision"],
            "total_samples": kpis["total_samples"],
        },
    }


def handle_terminal_command(command: str, selected_model: str = "") -> Dict[str, object]:
    cmd = (command or "").strip()
    lower = cmd.lower()
    print(f"[DEBUG] handle_terminal_command: command='{command}', selected_model='{selected_model}'")

    if selected_model:
        selected_name = canonical_model_name(selected_model)
        with state_lock:
            needs_refresh = state.selected_model != selected_name
        print(f"[DEBUG] selected_model check: current={state.selected_model}, new={selected_name}, needs_refresh={needs_refresh}")
        if needs_refresh:
            refresh_model_state(selected_name)
            emit_metrics_update()

    if not cmd:
        return {"message": "Empty command."}

    if lower.startswith("model "):
        model_name = canonical_model_name(cmd.split(" ", 1)[1].strip())
        print(f"[DEBUG] Processing model command: model_name={model_name}")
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


@app.route("/test-endpoint")
def test_endpoint():
    return jsonify({"status": "ok", "message": "Test endpoint works"})


@app.route("/api/bootstrap")
def api_bootstrap() -> object:
    return jsonify(app_bootstrap_payload())


@app.route("/api/model/switch", methods=["GET", "POST"])
def api_model_switch() -> object:
    """Switch ML model and return updated metrics"""
    try:
        print(f"[API] endpoint started")
        
        # Get model from parameter
        if request.method == "POST":
            new_model = request.json.get("model") if request.json else None
        else:
            new_model = request.args.get("model")
        
        if not new_model:
            new_model = state.selected_model
        
        print(f"[API] Switching to: {new_model}")
        
        # Change model if different
        if new_model != state.selected_model:
            with state_lock:
                refresh_model_state(new_model)
        
        print(f"[API] Building response")
        # Return just the essential data
        return jsonify({
            "status": "ok",
            "model": state.selected_model
        })
    except Exception as e:
        print(f"[ERROR]: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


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


@app.route("/api/test", methods=["GET"])
def api_test() -> object:
    """Test endpoint to verify GET works"""
    return jsonify({"status": "ok", "test": "works"})


@socketio.on("connect")
def socket_connect() -> None:
    try:
        print(f"[DEBUG] Socket connected! Client SID: {request.sid}")
        emit("terminal_message", {"message": "Socket connected to backend."})
        emit("serial_status", serial_status_payload())
        # Send current metrics on connect
        emit_metrics_update()
    except Exception as e:
        print(f"[ERROR] In socket_connect: {e}")
        import traceback
        traceback.print_exc()


@socketio.on("terminal_command")
def socket_terminal_command(data: Dict[str, str]) -> None:
    try:
        print(f"[DEBUG] Received terminal_command from {request.sid}: {data}")
        command = (data or {}).get("command", "")
        model = (data or {}).get("model", "")
        result = handle_terminal_command(command, model)
        emit("terminal_message", {"message": result.get("message", "OK")})
    except Exception as e:
        print(f"[ERROR] In socket_terminal_command: {e}")
        import traceback
        traceback.print_exc()


@socketio.on("switch_model")
def on_switch_model(data: dict) -> None:
    """Handle model switch request via Socket.IO"""
    try:
        new_model = data.get("model", state.selected_model) if data else state.selected_model
        print(f"[SOCKET] Model switch requested: {new_model}")
        
        if new_model != state.selected_model:
            with state_lock:
                refresh_model_state(new_model)
                print(f"[SOCKET] Model changed to {state.selected_model}")
        
        # Emit updated metrics to all clients
        emit_metrics_update()
    except Exception as e:
        print(f"[ERROR] In on_switch_model: {e}")
        import traceback
        traceback.print_exc()
        emit("error_message", {"error": str(e)})


if __name__ == "__main__":
    ensure_web_training_log_header()
    # Initialize with default model (ChatGPT)
    refresh_model_state("ChatGPT")
    print("[SERVER] Starting Flask app directly...")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
