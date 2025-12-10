# detect_realtime.py
import cv2
import numpy as np
import pytesseract
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"   # path to trained YOLO model (Ultralytics)
CONF_THRESH = 0.35
IOU_THRESH = 0.45

# optionally set tesseract cmd path (Windows)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# load model (Ultralytics YOLO)
model = YOLO(MODEL_PATH)  # this loads model and weights

def preprocess_plate(plate_img):
    # grayscale, resize, threshold for OCR; tuned for plate text
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # adaptive threshold / bilateral filtering
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def run_ocr(plate_img):
    img = preprocess_plate(plate_img)
    # Optional: configure Tesseract for alphanumeric only
    config = "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    text = pytesseract.image_to_string(img, config=config)
    # simple cleanup
    text = "".join(ch for ch in text if ch.isalnum())
    return text

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection (Ultralytics returns results object)
    results = model.predict(source=[frame], conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)  # returns Results for each image
    # results is a list (one per image)
    rs = results[0]
    boxes = rs.boxes  # Boxes object
    if boxes:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # xyxy tensor -> coords
            conf = float(box.conf[0])
            cls = int(box.cls[0])  # class index
            # draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            label = f"plate {conf:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

            # crop and OCR
            plate_img = frame[max(0,y1):y2, max(0,x1):x2]
            if plate_img.size != 0:
                text = run_ocr(plate_img)
                if text:
                    cv2.putText(frame, text, (x1, y2+30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

    cv2.imshow("Number Plate Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
