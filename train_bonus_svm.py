import os
import cv2
import joblib
import numpy as np

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATASET_DIR = "dataset_processed"
MODEL_PATH = "models/gesture_svm_model.pkl"

CLASSES = [
    "danger",
    "hand_raised",
    "safe",
    "stop"
]

IMAGE_SIZE = 128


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


def load_dataset():
    X = []
    y = []

    for label_id, class_name in enumerate(CLASSES):
        class_dir = os.path.join(DATASET_DIR, class_name)

        if not os.path.exists(class_dir):
            print(f"Missing folder: {class_dir}")
            continue

        for file_name in os.listdir(class_dir):
            file_path = os.path.join(class_dir, file_name)

            img = cv2.imread(file_path)

            if img is None:
                continue

            features = extract_features(img)

            X.append(features)
            y.append(label_id)

    return np.array(X), np.array(y)


def main():
    os.makedirs("models", exist_ok=True)

    X, y = load_dataset()

    if len(X) == 0:
        print("No images found. Run download_bonus_dataset.py and prepare_bonus_dataset.py first.")
        return

    print("Total images:", len(X))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = LinearSVC(max_iter=10000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)
    print(classification_report(y_test, predictions, target_names=CLASSES))

    joblib.dump(
        {
            "model": model,
            "classes": CLASSES
        },
        MODEL_PATH
    )

    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()