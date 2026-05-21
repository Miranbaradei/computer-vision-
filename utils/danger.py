import cv2
from utils.config import DANGER_ZONE


def analyze_danger(persons, hands, pose_gesture, model_gesture):
    reasons = []

    status = "SAFE"

    if not persons:
        return "SAFE", ["No person detected"]

    if hands:
        for hand_name, hand_pos in hands.items():
            if is_inside_zone(hand_pos, DANGER_ZONE):
                status = "DANGER"
                reasons.append(f"{hand_name} hand inside danger zone")

    if pose_gesture == "hand_raised":
        if status != "DANGER":
            status = "WARNING"
        reasons.append("Hand raised gesture detected")

    if model_gesture in ["danger", "stop"]:
        status = "DANGER"
        reasons.append(f"Gesture model detected {model_gesture}")

    if model_gesture == "hand_raised":
        if status != "DANGER":
            status = "WARNING"
        reasons.append("Gesture model detected hand_raised")

    if not reasons:
        reasons.append("Normal safe situation")

    return status, reasons


def is_inside_zone(point, zone):
    x, y = point
    x1, y1, x2, y2 = zone

    return x1 < x < x2 and y1 < y < y2


def draw_danger_zone(frame):
    x1, y1, x2, y2 = DANGER_ZONE

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "ROBOT DANGER ZONE",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


def draw_hands(frame, hands):
    if not hands:
        return

    for hand_name, hand_pos in hands.items():
        hx, hy = hand_pos

        cv2.circle(
            frame,
            (hx, hy),
            10,
            (255, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            hand_name,
            (hx + 10, hy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )


def draw_status(frame, status, reasons):
    if status == "SAFE":
        color = (0, 255, 0)
    elif status == "WARNING":
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    cv2.putText(
        frame,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        color,
        3
    )

    y = 90

    for reason in reasons[:3]:
        cv2.putText(
            frame,
            reason,
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
        y += 30