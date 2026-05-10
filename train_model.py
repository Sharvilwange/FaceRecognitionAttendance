import cv2
import os
import numpy as np
from PIL import Image

# Path to dataset
path = 'dataset'

# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Haar Cascade detector
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Function to get images and labels
def getImagesAndLabels(path):

    imagePaths = [
        os.path.join(path, f)
        for f in os.listdir(path)
    ]

    faceSamples = []
    ids = []

    for imagePath in imagePaths:

        # Convert image to grayscale
        PIL_img = Image.open(imagePath).convert('L')

        img_numpy = np.array(PIL_img, 'uint8')

        # Extract ID from filename
        id = int(os.path.split(imagePath)[-1].split(".")[1])

        faces = detector.detectMultiScale(img_numpy)

        for (x, y, w, h) in faces:
            faceSamples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)

    return faceSamples, ids

print("\n[INFO] Training faces...")

faces, ids = getImagesAndLabels(path)

recognizer.train(faces, np.array(ids))

# Create trainer folder if not exists
if not os.path.exists('trainer'):
    os.makedirs('trainer')

# Save trained model
recognizer.write('trainer/trainer.yml')

print("\n[INFO] Model trained successfully.")