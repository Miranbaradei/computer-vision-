import os
import subprocess
import sys


def run(command):
    print("\n====================================")
    print("Running:", command)
    print("====================================\n")

    result = subprocess.run(command, shell=True)

    if result.returncode != 0:
        print("\nError happened while running:")
        print(command)
        sys.exit(1)


def folder_has_images(folder):
    if not os.path.exists(folder):
        return False

    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                return True

    return False


def main():
    print("Starting Human-Robot Safety Project...")

    if not folder_has_images("dataset"):
        print("Dataset is empty. Downloading bonus dataset...")
        run("python .\\download_bonus_dataset.py")
    else:
        print("Dataset already exists. Skipping download.")

    if not folder_has_images("dataset_processed"):
        print("Processed dataset not found. Preparing dataset...")
        run("python .\\prepare_bonus_dataset.py")
    else:
        print("Processed dataset already exists. Skipping preparation.")

    if not os.path.exists("models\\gesture_svm_model.pkl"):
        print("Bonus model not found. Training SVM gesture model...")
        run("python .\\train_bonus_svm.py")
    else:
        print("Bonus model already exists. Skipping training.")

    print("Running main project...")
    run("python .\\main.py")


if __name__ == "__main__":
    main()