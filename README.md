# Chickpea Project

Full-stack architecture for chickpea classification using:

- ESP32-CAM firmware (Arduino/PlatformIO)
- Python backend bridge (`Flask + Flask-SocketIO + pyserial`)
- Web SPA frontend (`docs/html/index.html`)
- Existing AI scripts/notebooks under `chickpea-ai`

## Quick Start

1. Clone the repository from GitHub.
2. Open the repository root in VS Code.
3. Create a Python virtual environment in `chickpea-ai/` and install `chickpea-ai/requirements.txt`.
4. Run `python app.py` from the repository root to start the web interface and serial bridge.
5. Open `esp32-camera-firmware/` in a second VS Code window or add it as a second workspace folder when building the ESP32 firmware with PlatformIO.

## Project Layout

```text
chickpea-project/
├── app.py
├── README.md
├── docs/
│   ├── html/
│   │   ├── index.html
│   │   └── images/
│   ├── installation.md
│   └── legacy/
├── esp32-camera-firmware/
│   ├── platformio.ini
│   ├── ESP32_dataset/
│   │   └── ESP32_dataset.ino
│   ├── board_config.h
│   ├── camera_pins.h
│   └── partitions.csv
└── chickpea-ai/
        ├── requirements.txt
        ├── datasets/
        ├── results/
        └── src/
```

## 1. PlatformIO Installation and Validation

1. Install VS Code.
2. Install extension: **PlatformIO IDE**.
3. Open folder `esp32-camera-firmware` as the active PlatformIO workspace, or add it as a second folder to the main workspace.
4. Confirm `platformio.ini` is detected by PlatformIO.
5. Open PlatformIO Home and verify the project environment `esp32cam` is available.
6. Build and upload the firmware from the PlatformIO toolbar or with `pio run` / `pio run -t upload`.

Quick CLI validation (optional):

```powershell
cd esp32-camera-firmware
pio --version
pio project config
```

## 2. Compile and Flash ESP32-CAM

1. Connect ESP32-CAM using FTDI/USB-Serial adapter.
2. Put board in flashing mode if required (IO0 to GND, then reset).
3. Build firmware:

```powershell
cd esp32-camera-firmware
pio run
```

4. Upload firmware:

```powershell
pio run -t upload
```

5. Monitor serial output:

```powershell
pio device monitor -b 115200
```

Notes:

- Firmware sketch is `esp32-camera-firmware/ESP32_dataset/ESP32_dataset.ino`.
- Camera pin mapping comes from `esp32-camera-firmware/board_config.h`.

## 3. Python Environment for Web Backend and AI

From repo root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r chickpea-ai/requirements.txt
```

`chickpea-ai/requirements.txt` now includes:

- AI/data libs (`numpy`, `pandas`, `opencv-python`, `scikit-learn`, etc.)
- Web bridge libs (`flask`, `flask-socketio`, `python-socketio`, `pyserial`)

If you are working only inside the notebooks, activate the same environment before opening Jupyter so the notebook kernel sees the same packages.

## 4. Run the Full Web Interface (`app.py`)

From repo root:

```powershell
.venv\Scripts\Activate.ps1
python app.py
```

Then open:

- `http://127.0.0.1:5000`

The backend serves:

- SPA frontend from `docs/html/index.html`
- Static UI images from `docs/html/images/`
- Dataset images from `chickpea-ai/datasets/raw/`
- Serial control APIs and real-time terminal events via Socket.IO

The live camera overlay, capture reference flow, and `capture_manifest.csv` logging are all handled by the Python bridge.

## 5. What Is Connected Already

### Frontend (`docs/html/index.html`)

- COM port selector + baud selector + Connect/Disconnect button
- Real `fetch()` bootstrap for:
    - available serial ports
    - examples from manifest/dataset
    - confusion matrix and metrics
- Real-time terminal and action sync through Socket.IO:
    - `capture`, `capture reference`, `y`, `n`, `label <class>`, `save`, `status`
- Same command path for GUI buttons and terminal commands

### Backend (`app.py`)

- `Flask` routes for SPA, images, bootstrap data, serial APIs
- `Flask-SocketIO` for interactive terminal stream
- `pyserial` serial connection management with background reader
- Prepared model endpoint (`/api/model/predict`) to integrate ChatGPT/Gemini scripts

## 7. Workspace Layout

- Use the repository root when editing `app.py`, `docs/html/index.html`, `docs/installation.md`, or the notebooks.
- Use `esp32-camera-firmware/` when editing `platformio.ini`, the ESP32 sketch, or camera configuration files.
- Keep `chickpea-ai/requirements.txt` as the single source of truth for Python packages used by the backend and notebooks.

## 8. API/Socket Summary

REST:

- `GET /api/bootstrap`
- `GET /api/serial/ports`
- `GET /api/serial/status`
- `POST /api/serial/connect`
- `POST /api/serial/disconnect`
- `POST /api/model/predict`
- `POST /api/terminal/command`

Socket events:

- Client -> server: `terminal_command`
- Server -> client: `terminal_message`, `serial_status`, `capture_result`, `metrics_update`

## 9. Common Troubleshooting

- **No COM ports listed**: check USB driver/cable and close Arduino Serial Monitor/other apps.
- **Permission denied on COM**: another process is using the port.
- **Frontend opens but no live updates**: ensure `app.py` is running and browser can reach `127.0.0.1:5000`.
- **No dataset images shown**: confirm images exist under `chickpea-ai/datasets/raw/<Class>/`.
- **Manifest empty**: run capture flow and verify `chickpea-ai/datasets/processed/capture_manifest.csv`.
- **PlatformIO does not detect the sketch**: confirm `platformio.ini` uses `src_dir = ESP32_dataset` and that the folder was renamed correctly.
- **Python cannot find modules**: confirm the virtual environment is activated and `pip install -r chickpea-ai/requirements.txt` completed successfully.

## 10. Next Integration Step (Recommended)

Replace the placeholder prediction logic in `app.py` (`/api/model/predict` and terminal `capture` flow) with direct calls to your production scripts/notebooks for ChatGPT and Gemini.
