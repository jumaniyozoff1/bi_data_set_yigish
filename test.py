from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

img = cv2.imread("fucking_screenshot.png")

results = model(img)

print(results[0].boxes)