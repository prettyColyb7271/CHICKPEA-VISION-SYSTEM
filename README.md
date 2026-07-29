# Chickpea AI — Image Classification with Decision Trees

A complete pipeline for classifying chickpea images (Healthy, Damaged, Humidity, Rocks, Training)
using simulated sensor features (mean, standard deviation, RMS) extracted from BGR channels,
and a CART (Decision Tree) machine-learning model.

The project includes two model versions trained with the same dataset:
- **Gemini model**: baseline approach with color normalization
- **ChatGPT model**: enhanced with full feature set (color + texture + energy)

Both models achieve **≥ 80 % accuracy** on the blind-test (Training) folder.

---

## Project Description

Each chickpea image is processed as if it were a multi-axis sensor reading:
- Blue (B), Green (G), Red (R) channels simulate X, Y, Z sensor axes
- Three features are extracted per channel: Mean, Std Dev, RMS
- A Decision Tree (CART) classifier is trained on 70 % of the labelled data
- The remaining 30 % is used for evaluation; a separate blind-test folder validates generalization

The dataset is organized into five categories: **Damaged**, **Healthy**, **Humidity**, **Rocks**, **Training**.

---

## Project Structure

- app.py: Flask web bridge between the ESP32 and the browser
- requirements.txt: Python dependency versions
- README.md: this file
- chickpea-ai/: main AI code and data, has its own requirements.txt
  - datasets/raw/: labelled images, split in Damaged, Healthy, Humidity, Rocks and Training (Training is the blind-test folder, not used for training)
  - datasets/processed/chickpea_dataset.csv: feature dataset generated after running the notebooks
  - draft_nootebooks/: Draft_full_codes.ipynb (both models end to end) and Draft_explication_parts_codes.ipynb (step by step, explained)
  - notebooks/: 01_complete_code.ipynb and 02_code_explained.ipynb
- esp32-camera-firmware/: Arduino/PlatformIO firmware for the ESP32-CAM
- docs/: HTML interface and documentation

---

## Quick Start (For End Users)

```bash
# 1. Clone the repository
git clone <your-github-repo-url>
cd CHICKPEA-PROJECT

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Flask web application
python app.py
```

The web interface will be available at `http://localhost:5000/`

---

## Preventing "Old Backend" Problems (Recommended Daily Routine)

If the UI shows old behavior (for example, command messages that do not match the current code),
the most common cause is a previous Python server still running on port 5000.

Use this startup routine every time before testing:

### Windows (PowerShell)

1. Close any old backend process listening on port 5000:

```powershell
$p = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty OwningProcess
if ($p) { Stop-Process -Id $p -Force }
```

2. Start backend from the project root:

```powershell
cd "C:\Users\Lindita\Desktop\CONTROL INTELIGENTE (CI)\CHICKPEA PROJECT"
python app.py
```

3. Hard refresh the browser once (`Ctrl+F5`) to avoid cached frontend code.

4. Optional sanity check (recommended):

```powershell
$body = @{ command = 'zzz??'; model = 'ChatGPT' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:5000/api/terminal/command' -ContentType 'application/json' -Body $body
```

Expected: message should include the exact unknown command text. If you still see older message format,
you are still hitting an old process or cached page.

### Why this happens

- Flask dev server can remain alive after interrupted runs.
- A second launch may fail or attach to a different terminal view, while the old process keeps serving requests.
- Browser cache may still render old JavaScript behavior until hard refresh.

### Quick recovery checklist

1. Kill port 5000 listener.
2. Start `python app.py` from project root.
3. Hard refresh browser (`Ctrl+F5`).
4. Re-test capture and correction flow.

---

## Installation

### Requirements
- Python 3.10 or higher
- Git

### Steps

```bash
# 1. Clone the repository
git clone <your-github-repo-url>
cd CHICKPEA-PROJECT

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## Usage — Step by Step

> **Important:** Always run Jupyter from the **project root** folder so that
> relative paths (`pathlib.Path("chickpea-ai") / "datasets" / "raw"`) resolve correctly.

### Step 1 — Download the dataset

Download the image dataset from Zenodo (DOI: [10.5281/zenodo.21438434](https://doi.org/10.5281/zenodo.21438434)) and place the
extracted folders under `chickpea-ai/datasets/raw/`.

Expected structure:
```
chickpea-ai/datasets/raw/
    Damaged/
    Healthy/
    Humidity/
    Rocks/
    Training/
```

### Step 2 — Open Jupyter

```bash
# From the project root:
jupyter notebook
```

### Step 3 — Run the notebooks

| Notebook | Purpose |
|---|---|
| `chickpea-ai/draft_nootebooks/Draft_full_codes.ipynb` | Runs both models end-to-end and saves all outputs |
| `chickpea-ai/draft_nootebooks/Draft_explication_parts_codes.ipynb` | Step-by-step explained version for documentation |

**Run all cells** in `Draft_full_codes.ipynb`. The following files will be generated
in the `translate_english/` folder (created automatically):

| File | Description |
|---|---|
| `dataset_garbanzo.csv` | Feature matrix for the Gemini model |
| `dataset_garbanzo_chatgpt.csv` | Feature matrix for the ChatGPT model |
| `arbol_garbanzos_final_Gemini.png` | Decision tree visualization — Gemini |
| `arbol_garbanzos_ChatGPT.png` | Decision tree visualization — ChatGPT |
| `matriz_confusion_Gemini.png` | Confusion matrix — Gemini |
| `matriz_confusion_ChatGPT.png` | Confusion matrix — ChatGPT |
| `metricas_clasificacion_Gemini.txt` | Classification report — Gemini |
| `metricas_ChatGPT.txt` | Classification report — ChatGPT |
| `revision_examen_30porciento_Gemini.csv` | Per-image audit — Gemini (30 % test) |
| `revision_detallada_ChatGPT.csv` | Per-image audit — ChatGPT (30 % test) |

### Step 4 — Interpret results

- Check the confusion matrix PNGs to see which categories are most confused
- Review the TXT classification reports for Precision, Recall, and F1-score
- The final accuracy printout at the end of Phase F/G shows blind-test performance

---

## For Developers — Verification & Testing

The `verification/` folder contains scripts and reports used during development and quality assurance:

| File | Purpose |
|---|---|
| `validation_check.py` | System validation script — checks all imports, dependencies, and file structure |
| `validate_notebooks.py` | Notebook validation — verifies JSON structure and code cell syntax |
| `run_kfold.py` | K-Fold cross-validation runner |
| `VALIDATION_REPORT.md` | Complete validation report generated during QA |
| `01_complete_code_script.py` | Exported script from notebook 01 |
| `02_code_explained_script.py` | Exported script from notebook 02 |

**To run validation:**
```bash
# From the project root:
python verification/validation_check.py
python verification/validate_notebooks.py
```

These scripts are **not required** for normal usage, they are provided for developers who want to verify the integrity of the installation and code.

---

## Dependencies

All pinned versions are in `requirements.txt` (root) and `chickpea-ai/requirements.txt`. This is the full list of libraries used across the notebooks, the AI scripts, the Flask backend and the ESP32 firmware.

### Data science and machine learning (notebooks, `chickpea-ai/`, `verification/`)

| Library | Version | Used for |
|---|---|---|
| numpy | 2.5.0 | Numerical arrays, mean/std/RMS calculations for each BGR channel |
| pandas | 3.0.3 | Building and reading the feature dataset (CSV), filtering by class |
| opencv-python (cv2) | 4.13.0.92 | Reading images, color/channel handling, resizing |
| scikit-learn | 1.9.0 | `DecisionTreeClassifier` (CART), `train_test_split`, `StratifiedKFold`, `cross_val_score`, accuracy/precision/recall/F1 metrics |
| matplotlib | 3.11.0 | Plotting the decision tree and confusion matrix |
| seaborn | 0.13.2 | Confusion matrix heatmap styling |

### Web backend (`app.py`, `chickpea-ai/src/`)

| Library | Purpose |
|---|---|
| Flask | HTTP routes for the SPA, dataset images and REST API |
| Flask-SocketIO | Real-time terminal/event stream between backend and browser |
| python-socketio | Socket.IO client, used by test scripts to talk to the server |
| eventlet | Async worker used by Flask-SocketIO |
| pyserial (serial) | Serial communication with the ESP32-CAM over USB |

### Notebooks and development tools

| Library | Purpose |
|---|---|
| Jupyter / notebook / ipykernel | Running and editing the `.ipynb` notebooks |

### Python standard library (already included with Python, no install needed)

`os`, `sys`, `csv`, `json`, `random`, `base64`, `copy`, `logging`, `threading`, `time`, `datetime`, `pathlib`, `dataclasses`, `typing`

### ESP32 firmware (`esp32-camera-firmware/`)

| Library | Purpose |
|---|---|
| Arduino-ESP32 framework (camera stack) | Camera driver and board support, provided by PlatformIO's `espressif32` platform |
| ArduinoJson | Building/parsing JSON messages sent over serial to the Python backend |

---

## Team

- Linda Alessandra López Bay

**Project:** Chickpea Vision System  
**Subject:** Intelligent Control  
**Teacher:** Victor Hugo Benítez Baltazar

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
