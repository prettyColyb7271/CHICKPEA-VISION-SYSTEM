# Installation Guide

## 1. Clone the Repository

Clone the project from GitHub and open the repository root in VS Code.

```bash
git clone <your-github-repository-url>
cd CHICKPEA PROJECT
code .
```

If you prefer a multi-root workspace, keep the repository root open for the Python/backend side and add `esp32-camera-firmware/` as a second folder when working on the ESP32 firmware.

## 2. Python Environment and Dependencies

The Python side uses the shared dependency list in `chickpea-ai/requirements.txt`.

```bash
cd chickpea-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the libraries used by the capture script, the Flask backend, and the notebooks, including `numpy`, `pandas`, `opencv-python`, `scikit-learn`, `flask`, `flask-socketio`, `python-socketio`, and `pyserial`.

## 3. Python Capture and Web Backend

Run the capture script from the repository root or from `chickpea-ai/` depending on the file you are testing.

```bash
cd chickpea-ai
.venv\Scripts\Activate.ps1
python src/capture/capture_dataset.py
```

Captured images are saved under `datasets/raw/<class>/` and the capture manifest is written to `datasets/processed/capture_manifest.csv`.

To launch the web interface and serial bridge, run the Flask app from the repository root:

```bash
cd ..
.venv\Scripts\Activate.ps1
python app.py
```

The web UI is served from `docs/html/index.html`, and the live assets are loaded from `docs/html/images/` and `chickpea-ai/datasets/raw/`.

## 4. ESP32 Firmware in PlatformIO

Open `esp32-camera-firmware/` in a separate VS Code window or add it as a second workspace folder.

1. Install the PlatformIO IDE extension.
2. Confirm that `platformio.ini` points to `ESP32_dataset/`.
3. Edit `esp32-camera-firmware/board_config.h` with your Wi-Fi credentials and camera pin settings.
4. Build the firmware from the PlatformIO sidebar or with the CLI.

```bash
cd esp32-camera-firmware
pio run
pio run -t upload
```

The ESP32 sketch is `ESP32_dataset/ESP32_dataset.ino`, and the serial output is configured for the Python bridge in `app.py`.

## 5. Recommended Workspace Layout

- Open the repository root when editing `app.py`, the notebooks, or the HTML frontend.
- Open `esp32-camera-firmware/` when editing firmware or running PlatformIO build/upload tasks.
- Keep the Python virtual environment in `chickpea-ai/.venv` so the notebooks and backend share the same dependencies.
