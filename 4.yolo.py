from ultralytics import YOLO
import cv2

# Load image
img = cv2.imread("ppl.jpg")
if img is None:
	raise Exception("Image not found")
# Select YOLO version here
# Options: yolov8n.pt , yolov9c.pt , yolov10n.pt
model_name = "yolov8n.pt"

print("Running YOLO detection using:", model_name)

# Load model

model = YOLO(model_name)


# Run detection
results = model(img, conf=0.5)

# Draw bounding boxes
result = results[0]   
for box in result.boxes:
    x1,y1,x2,y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])
    cls = int(box.cls[0])
    label = model.names[cls]
    cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
    cv2.putText(img,f"{label} {conf:.2f}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0), 2)


# Show result
cv2.imshow("Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()