from ultralytics import YOLO
from utils.config import YOLO_MODEL_PATH, PERSON_CONFIDENCE


model = YOLO(YOLO_MODEL_PATH)


def detect_persons(frame):
    results = model(frame, verbose=False)

    persons = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id == 0 and conf >= PERSON_CONFIDENCE:
                x1, y1, x2, y2 = box.xyxy[0]

                persons.append({
                    "box": (
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ),
                    "confidence": conf
                })

    return persons


def draw_persons(frame, persons):
    import cv2

    for person in persons:
        x1, y1, x2, y2 = person["box"]
        conf = person["confidence"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Person {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )