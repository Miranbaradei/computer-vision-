import os
import cv2
import joblib
import numpy as np


SVM_MODEL_PATH = "models/gesture_svm_model.pkl"
IMAGE_SIZE = 128

gesture_model = None
gesture_classes = None


def load_gesture_model():
    global gesture_model, gesture_classes

    if os.path.exists(SVM_MODEL_PATH):
        data = joblib.load(SVM_MODEL_PATH)
        gesture_model = data["model"]
        gesture_classes = data["classes"]
        print("Bonus SVM gesture model loaded successfully.")
    else:
        print("Bonus SVM gesture model not found. Using pose-based gesture rules only.")


def extract_features(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog = cv2.HOGDescriptor(
        _winSize=(128, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )

    features = hog.compute(gray)
    return features.flatten()


def predict_gesture_from_frame(frame):
    if gesture_model is None:
        return "unknown", 0.0

    features = extract_features(frame)
    features = np.array(features).reshape(1, -1)

    prediction = gesture_model.predict(features)[0]

    if hasattr(gesture_model, "decision_function"):
        scores = gesture_model.decision_function(features)
        confidence = float(np.max(scores))
    else:
        confidence = 1.0

    gesture_name = gesture_classes[int(prediction)]

    return gesture_name, confidence

