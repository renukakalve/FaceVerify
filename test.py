import cv2
import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from datetime import datetime
import csv
import os

# Load data
with open("data/faces_data.pkl", "rb") as f:
    faces = pickle.load(f)

with open("data/names.pkl", "rb") as f:
    labels = pickle.load(f)

faces = np.array(faces)
labels = np.array(labels)

print("Faces shape:", faces.shape)
print("Labels:", len(labels))

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(faces, labels)

video = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

os.makedirs("attendance", exist_ok=True)
attendance_file = f"attendance/attendance_{datetime.now().date()}.csv"

if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

marked = set()

while True:
    ret, frame = video.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        crop = gray[y:y+h, x:x+w]
        resized = cv2.resize(crop, (50,50)).flatten().reshape(1, -1)

        name = knn.predict(resized)[0]

        if name not in marked:
            marked.add(name)
            with open(attendance_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name, datetime.now().strftime("%H:%M:%S")])

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0,0,255), 2)

    cv2.imshow("FaceVerify Attendance", frame)

    if cv2.waitKey(1) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
