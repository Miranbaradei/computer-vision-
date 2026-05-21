import os
import cv2


INPUT_DIR = "dataset"
OUTPUT_DIR = "dataset_processed"

CLASSES = [
    "danger",
    "hand_raised",
    "safe",
    "stop"
]

IMAGE_SIZE = 128


def augment_image(img):
    augmented = []

    augmented.append(img)

    flipped = cv2.flip(img, 1)
    augmented.append(flipped)

    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=25)
    augmented.append(bright)

    dark = cv2.convertScaleAbs(img, alpha=0.8, beta=-15)
    augmented.append(dark)

    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    augmented.append(blurred)

    return augmented


def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for class_name in CLASSES:
        input_class_dir = os.path.join(INPUT_DIR, class_name)
        output_class_dir = os.path.join(OUTPUT_DIR, class_name)

        os.makedirs(output_class_dir, exist_ok=True)

        if not os.path.isdir(input_class_dir):
            print(f"Missing input folder: {input_class_dir}")
            continue

        count = 0

        for root, dirs, files in os.walk(input_class_dir):
            for file_name in files:
                if not file_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue

                file_path = os.path.join(root, file_name)

                img = cv2.imread(file_path)

                if img is None:
                    continue

                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

                augmented_images = augment_image(img)

                for aug_img in augmented_images:
                    save_path = os.path.join(
                        output_class_dir,
                        f"{class_name}_{count}.jpg"
                    )

                    cv2.imwrite(save_path, aug_img)
                    count += 1

        print(f"{class_name}: {count} processed images")

    print("Dataset prepared successfully.")


if __name__ == "__main__":
    process_dataset()