#pip install ultralytics face_recognition imutils dlib opencv-python matplotlib
#install http://dlib.net/files/mmod_human_face_detector.dat.bz2 and place mmod_human_face_detector.dat in your project folder
import cv2
import time
import dlib
import face_recognition
from ultralytics import YOLO
import matplotlib.pyplot as plt

# ===== LOAD IMAGE =====
image_path = "input.jpg"   # put your image name here
image = cv2.imread(image_path)

# ===== LOAD MODELS =====
yolo_model = YOLO("yolov8n.pt")
hog_detector = dlib.get_frontal_face_detector()
cnn_detector = dlib.cnn_face_detection_model_v1("mmod_human_face_detector.dat")

haar_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ===== DETECTION FUNCTIONS =====

def detect_yolo(img):
    start = time.time()
    results = yolo_model(img)
    end = time.time()

    count = 0
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # person class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                count += 1

    return img, count, end - start


def detect_facenet(img):
    start = time.time()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb)
    end = time.time()

    for (top, right, bottom, left) in boxes:
        cv2.rectangle(img, (left, top), (right, bottom), (255, 0, 0), 2)

    return img, len(boxes), end - start


def detect_dlib_cnn(img):
    start = time.time()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    detections = cnn_detector(rgb)
    end = time.time()

    for d in detections:
        x1, y1 = d.rect.left(), d.rect.top()
        x2, y2 = d.rect.right(), d.rect.bottom()
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return img, len(detections), end - start


def detect_hog_svm(img):
    start = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detections = hog_detector(gray)
    end = time.time()

    for d in detections:
        x1, y1 = d.left(), d.top()
        x2, y2 = d.right(), d.bottom()
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)

    return img, len(detections), end - start


def detect_haar(img):
    start = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = haar_cascade.detectMultiScale(gray, 1.3, 5)
    end = time.time()

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)

    return img, len(faces), end - start


# ===== DISPLAY FUNCTION =====
def show_image(img, title):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title(title)
    plt.axis('off')
    plt.show()


# ===== MAIN RUN FUNCTION =====
def run(choice):
    img_copy = image.copy()

    if choice == 1:
        result, count, t = detect_yolo(img_copy)
        method = "YOLOv8"

    elif choice == 2:
        result, count, t = detect_facenet(img_copy)
        method = "FaceNet"

    elif choice == 3:
        result, count, t = detect_dlib_cnn(img_copy)
        method = "Dlib CNN"

    elif choice == 4:
        result, count, t = detect_hog_svm(img_copy)
        method = "HOG + SVM"

    elif choice == 5:
        result, count, t = detect_haar(img_copy)
        method = "Haar Cascade"

    else:
        print("Invalid choice")
        return

    print(f"\nMethod: {method}")
    print(f"Faces Detected: {count}")
    print(f"Time Taken: {t:.4f} sec")

    show_image(result, method)


# ===== MENU =====
while True:
    print("""
1. YOLOv8
2. FaceNet
3. Dlib CNN
4. HOG + SVM
5. Haar Cascade
6. Exit
""")

    choice = int(input("Enter choice: "))

    if choice == 6:
        break

    run(choice)