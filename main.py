import cv2
import threading
import winsound

from utils.config import CAMERA_ID, ALARM_PATH
from utils.detection import detect_persons, draw_persons
from utils.pose import detect_pose, draw_pose, get_hand_positions, detect_pose_gesture
from utils.gesture import load_gesture_model, predict_gesture_from_frame
from utils.danger import analyze_danger, draw_danger_zone, draw_hands, draw_status


alarm_running = False


def play_alarm():
    global alarm_running

    if alarm_running:
        return

    alarm_running = True

    try:
        winsound.PlaySound(ALARM_PATH, winsound.SND_FILENAME)
    except Exception as e:
        print("Alarm error:", e)

    alarm_running = False

def main():
    load_gesture_model()

    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print("Error: Camera could not be opened.")
        return

    print("Human-Robot Collaboration Safety System started.")
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to read frame.")
            break

        height, width, _ = frame.shape

        persons = detect_persons(frame)
        draw_persons(frame, persons)

        pose_results = detect_pose(frame)
        draw_pose(frame, pose_results)

        hands = get_hand_positions(pose_results, width, height)
        pose_gesture = detect_pose_gesture(pose_results, width, height)

        model_gesture, gesture_confidence = predict_gesture_from_frame(frame)

        status, reasons = analyze_danger(
            persons,
            hands,
            pose_gesture,
            model_gesture
        )

        draw_danger_zone(frame)
        draw_hands(frame, hands)
        draw_status(frame, status, reasons)

        cv2.putText(
            frame,
            f"Pose Gesture: {pose_gesture}",
            (30, height - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Model Gesture: {model_gesture} {gesture_confidence:.2f}",
            (30, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        if status == "DANGER":
            threading.Thread(target=play_alarm, daemon=True).start()

        cv2.imshow("Human-Robot Collaboration Safety", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()