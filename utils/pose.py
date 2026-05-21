import mediapipe as mp


mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def detect_pose(frame):
    rgb = frame[:, :, ::-1]
    results = pose_model.process(rgb)
    return results


def draw_pose(frame, results):
    if results.pose_landmarks:
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )


def get_hand_positions(results, frame_width, frame_height):
    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark

    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
    left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]

    return {
        "right": (
            int(right_wrist.x * frame_width),
            int(right_wrist.y * frame_height)
        ),
        "left": (
            int(left_wrist.x * frame_width),
            int(left_wrist.y * frame_height)
        )
    }


def get_shoulder_positions(results, frame_width, frame_height):
    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark

    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]

    return {
        "right": (
            int(right_shoulder.x * frame_width),
            int(right_shoulder.y * frame_height)
        ),
        "left": (
            int(left_shoulder.x * frame_width),
            int(left_shoulder.y * frame_height)
        )
    }


def hand_inside_zone(hand_pos, zone):
    x, y = hand_pos
    x1, y1, x2, y2 = zone

    return x1 < x < x2 and y1 < y < y2


def detect_pose_gesture(results, frame_width, frame_height):
    hands = get_hand_positions(results, frame_width, frame_height)
    shoulders = get_shoulder_positions(results, frame_width, frame_height)

    if not hands or not shoulders:
        return "unknown"

    right_hand_y = hands["right"][1]
    left_hand_y = hands["left"][1]

    right_shoulder_y = shoulders["right"][1]
    left_shoulder_y = shoulders["left"][1]

    if right_hand_y < right_shoulder_y or left_hand_y < left_shoulder_y:
        return "hand_raised"

    return "safe"