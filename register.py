import cv2
import os

# Create dataset folder if not exists
if not os.path.exists("dataset"):
    os.makedirs("dataset")

# Ask for user ID
face_id = input("Enter User ID: ")

# Start webcam
cam = cv2.VideoCapture(0)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

print("\n[INFO] Initializing face capture...")

count = 0

while True:
    ret, img = cam.read()

if not ret:
    print("[ERROR] Webcam access failed.")
    break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Draw rectangle
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        count += 1

        # Save image
        cv2.imwrite(
            f"dataset/User.{face_id}.{count}.jpg",
            gray[y:y+h, x:x+w]
        )

        # Show count
        cv2.putText(
            img,
            str(count),
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    cv2.imshow('Register Face', img)

    # Stop after 50 images
    if count >= 50:
        break

    # Press q to quit
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

print("\n[INFO] Face capture completed.")

cam.release()
cv2.destroyAllWindows()