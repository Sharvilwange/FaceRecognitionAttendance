
import cv2
import pandas as pd
from datetime import datetime
import os

# Create attendance folder if not exists
if not os.path.exists("attendance"):
    os.makedirs("attendance")

# LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load trained model
recognizer.read('trainer/trainer.yml')

# Haar Cascade
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Font
font = cv2.FONT_HERSHEY_SIMPLEX

# Example user mapping
names = ['', 'Sharvil']

# Start webcam
cam = cv2.VideoCapture(0)

print("\n[INFO] Starting attendance system...")
print("[INFO] Press 'q' to exit.")

marked_ids = set()

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Predict face
        id, confidence = recognizer.predict(
            gray[y:y+h, x:x+w]
        )

        # Lower confidence = better match
        if confidence < 70:

        name = names[id] if id < len(names) else "Unknown"
        confidence_text = f"{round(100 - confidence)}%"

            # Mark attendance once per day
            if id not in marked_ids:

                now = datetime.now()

                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                file_path = "attendance/attendance.csv"

                already_marked = False

                # Check existing attendance
                if os.path.exists(file_path):

                    existing_df = pd.read_csv(file_path)

                    today_entries = existing_df[
                        (existing_df["ID"] == id) &
                        (existing_df["Date"] == date)
                    ]

                    if not today_entries.empty:
                        already_marked = True

                # Mark attendance only once per day
                if not already_marked:

                    attendance_data = {
                        "ID": [id],
                        "Name": [name],
                        "Date": [date],
                        "Time": [time]
                    }

                    df = pd.DataFrame(attendance_data)

                    if os.path.exists(file_path):
                        df.to_csv(
                            file_path,
                            mode='a',
                            header=False,
                            index=False
                        )
                    else:
                        df.to_csv(
                            file_path,
                            index=False
                        )

                    print(f"[INFO] Attendance marked for {name}")

                marked_ids.add(id)

        else:
            name = "Unknown"
            confidence_text = "0%"

        # Display name
        cv2.putText(
            img,
            str(name),
            (x+5, y-5),
            font,
            1,
            (255, 255, 255),
            2
        )

        # Display confidence
        cv2.putText(
            img,
            confidence_text,
            (x+5, y+h-5),
            font,
            1,
            (255, 255, 0),
            1
        )

    cv2.imshow('Attendance System', img)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("\n[INFO] Attendance session ended.")

cam.release()
cv2.destroyAllWindows()