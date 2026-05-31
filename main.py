from ultralytics import YOLO
import cv2
import os

VIDEO_PATH = "datasetuchun.mp4"   
MODEL = "yolov8n.pt"

SAVE_DIR = "datajon"

START_NUM = 100
END_NUM = 250

FRAME_SKIP = 30
CONF = 0.50
MIN_BOX_AREA = 2500

VEHICLE_CLASSES = [1, 2, 3, 5, 7]
# bicycle, car, motorcycle, bus, truck

os.makedirs(SAVE_DIR, exist_ok=True)

model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO_PATH)

frame_id = 0
current_num = START_NUM

while cap.isOpened() and current_num <= END_NUM:

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    if frame_id % FRAME_SKIP != 0:
        continue

    results = model(
        frame,
        conf=CONF,
        verbose=False
    )

    keep_frame = False

    boxes = results[0].boxes

    if boxes is not None:

        for box in boxes:

            cls_id = int(box.cls[0])

            if cls_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = box.xyxy[0]

            area = (x2 - x1) * (y2 - y1)

            if area >= MIN_BOX_AREA:
                keep_frame = True
                break

    if keep_frame:

        filename = os.path.join(
            SAVE_DIR,
            f"vehicle_{current_num}.jpg"
        )

        cv2.imwrite(filename, frame)

        print(f"Saved: vehicle_{current_num}.jpg")

        current_num += 1

cap.release()

print("\nTayyor!")
print(f"{current_num - START_NUM} ta rasm saqlandi.")