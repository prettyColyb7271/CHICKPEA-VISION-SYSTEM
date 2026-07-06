import csv
import os
import serial
import cv2
import numpy as np
import sys
from datetime import datetime
from pathlib import Path

# --- SCALE CONFIGURATION ---
PIXELS_PER_MM = 13

# --- PATH CONFIGURATION ---
BASE_PATH = Path(__file__).resolve().parents[2] / "datasets" / "raw"
PROCESSED_PATH = Path(__file__).resolve().parents[2] / "datasets" / "processed"
MANIFEST_PATH = PROCESSED_PATH / "capture_manifest.csv"
ROUTES = {
    ord('h'): ("Healthy", BASE_PATH / "Healthy"),
    ord('u'): ("Humidity", BASE_PATH / "Humidity"),
    ord('k'): ("Rocks", BASE_PATH / "Rocks"),
    ord('d'): ("Damaged", BASE_PATH / "Damaged"),
    ord('t'): ("Training", BASE_PATH / "Training"),
}

for _, ruta in ROUTES.values():
    ruta.mkdir(parents=True, exist_ok=True)

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

if not MANIFEST_PATH.exists():
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["timestamp", "key", "action", "label", "filename", "filepath", "pixels_per_mm"])

# --- SERIAL CONNECTION ---
PORT = os.getenv("ESP32_SERIAL_PORT", "COM8")
BAUD_RATE = 500000

try:
    ser = serial.Serial(
        port=PORT,
        baudrate=BAUD_RATE,
        timeout=0.1,
        dsrdtr=False,
        rtscts=False
    )
    
    ser.dtr = False
    ser.rts = False
    
    ser.set_buffer_size(rx_size=10**7, tx_size=10**7)
    ser.reset_input_buffer()
    
    print(f"Connected on {PORT}.")
    print("Controls: h=Healthy, u=Humidity, k=Rocks, d=Damaged, t=Training, r=scale reference, q=quit")
    
except Exception as e:
    print(f"Error opening serial connection: {e}")
    sys.exit()

stream_bytes = b''
last_frame = None

def draw_scale_overlay(img):
    temp_img = img.copy()
    h, w = temp_img.shape[:2]
    inicio_y = 40
    color_negro = (0, 0, 0)
    
    cv2.line(temp_img, (0, inicio_y), (w, inicio_y), color_negro, 1)
    max_mm = int(w / PIXELS_PER_MM)
    
    for mm in range(max_mm + 1):
        x = int(mm * PIXELS_PER_MM)
        if mm % 10 == 0:
            cv2.line(temp_img, (x, inicio_y - 15), (x, inicio_y + 15), color_negro, 2)
            if x < w - 20: 
                cv2.putText(temp_img, f"{mm//10}cm", (x + 2, inicio_y - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_negro, 1)
        elif mm % 5 == 0:
            cv2.line(temp_img, (x, inicio_y - 8), (x, inicio_y + 8), color_negro, 1)
        else:
            cv2.line(temp_img, (x, inicio_y - 4), (x, inicio_y + 4), color_negro, 1)
            
    return temp_img


def register_capture(timestamp, key, action, label, filename, filepath):
    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow([timestamp, key, action, label, filename, filepath, PIXELS_PER_MM])

cv2.namedWindow('VISOR', cv2.WINDOW_AUTOSIZE)

try:
    while True:
        waiting = ser.in_waiting
        if waiting > 0:
            stream_bytes += ser.read(waiting)
            
            if len(stream_bytes) > 500000:
                stream_bytes = stream_bytes[-250000:]

        start = stream_bytes.find(b'\xff\xd8')
        end = stream_bytes.find(b'\xff\xd9', start)

        if start != -1 and end != -1:
            jpg = stream_bytes[start:end+2]
            stream_bytes = stream_bytes[end+2:]

            if len(jpg) > 1000:
                img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    last_frame = img.copy() 
                    img_visualizacion = draw_scale_overlay(img)
                    cv2.imshow('VISOR', img_visualizacion)
                else:
                    stream_bytes = b''

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        
        elif key == ord('r') and last_frame is not None:
            scale_reference = draw_scale_overlay(last_frame)
            path_ref = PROCESSED_PATH / f"SCALE_REFERENCE_{PIXELS_PER_MM}PXMM.png"
            cv2.imwrite(str(path_ref), scale_reference)
            register_capture(
                datetime.now().isoformat(timespec="seconds"),
                "r",
                "reference",
                "SCALE_REFERENCE",
                path_ref.name,
                str(path_ref.resolve())
            )
            print(f"Scale reference saved: {path_ref.name}")

        elif key in ROUTES and last_frame is not None:
            class_name, destination_folder = ROUTES[key]
            fecha_str = datetime.now().strftime("%d-%m-%Y")
            
            # --- IMPROVED COUNTER LOGIC ---
            archivos_existentes = [f.name for f in destination_folder.iterdir() if f.is_file() and f.name.startswith(f"{fecha_str}_{class_name}")]
            
            if archivos_existentes:
                numeros = []
                for f in archivos_existentes:
                    try:
                        # Look for the number immediately before the .png extension
                        partes = f.replace('.png', '').split('_')
                        numeros.append(int(partes[-1]))
                    except:
                        continue
                contador = max(numeros) + 1 if numeros else 1
            else:
                contador = 1
            
            file_name = f"{fecha_str}_{class_name}_{PIXELS_PER_MM}PXMM_{contador:03d}.png"
            output_path = destination_folder / file_name
            cv2.imwrite(str(output_path), last_frame)
            register_capture(
                datetime.now().isoformat(timespec="seconds"),
                chr(key),
                "image",
                class_name,
                file_name,
                str(output_path.resolve())
            )
            print(f"Image saved in {class_name}: {file_name}")

except KeyboardInterrupt:
    pass
finally:
    if 'ser' in locals() and ser.is_open:
        ser.close()
    cv2.destroyAllWindows()