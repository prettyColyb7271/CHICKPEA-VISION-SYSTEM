# ESP32 Camera Firmware

Firmware files for ESP32-CAM image acquisition.

This folder is the PlatformIO workspace for the firmware only. Open it in VS Code when building or uploading the ESP32 sketch.

## Requirements

- Visual Studio Code
- PlatformIO IDE extension (recommended)

## Setup

1. Open the `esp32-camera-firmware` folder in VS Code, or add it as a second folder in the main workspace.
2. Install PlatformIO IDE if it is not already installed.
3. Confirm that `platformio.ini` points to `ESP32_dataset/`.
4. Edit `board_config.h` with your Wi-Fi settings and camera configuration.
5. Build and upload to ESP32-CAM.

### Useful commands

```bash
pio run
pio run -t upload
pio device monitor -b 500000
```

## Important Files

- `code_dataset_references.py`
- `ESP32_dataset/ESP32_dataset.ino`
- `app_httpd.cpp`
- `board_config.h`
- `camera_pins.h`
- `camera_index.h`
- `partitions.csv`
