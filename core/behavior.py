import numpy as np
from collections import deque

LEFT_EYE  = [36, 37, 38, 39, 40, 41]
RIGHT_EYE = [42, 43, 44, 45, 46, 47]
MOUTH     = list(range(48, 68))
NOSE_TIP  = 30


def ear(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C + 1e-6)


def mar(mouth):
    A = np.linalg.norm(mouth[13] - mouth[19])
    B = np.linalg.norm(mouth[14] - mouth[18])
    C = np.linalg.norm(mouth[15] - mouth[17])
    D = np.linalg.norm(mouth[12] - mouth[16])
    return (A + B + C) / (3.0 * D + 1e-6)


def get_eye_state(shape, threshold: float = 0.20):
    """
    threshold: EAR 低于此值判定为闭眼（GUI 可调）
    """
    left_eye  = shape[LEFT_EYE]
    right_eye = shape[RIGHT_EYE]
    avg = (ear(left_eye) + ear(right_eye)) / 2

    if avg < threshold:
        return "Closed"
    return "Open"


def get_gaze_direction(shape, angle_threshold: float = 12.0):
    left_eye = shape[LEFT_EYE]
    right_eye = shape[RIGHT_EYE]
    eye_center = np.mean(np.vstack((left_eye, right_eye)), axis=0)
    nose_tip = shape[NOSE_TIP]

    eye_width = np.linalg.norm(left_eye[0] - right_eye[3]) + 1e-6
    face_scale = np.linalg.norm(shape[27] - shape[8]) + 1e-6

    dx = (nose_tip[0] - eye_center[0]) / eye_width
    dy = (nose_tip[1] - eye_center[1]) / face_scale
    horizontal_angle = np.degrees(np.arctan(dx))
    vertical_angle = np.degrees(np.arctan(dy - 0.46))
    threshold = max(1.0, float(angle_threshold))

    if horizontal_angle > threshold:
        return "Left"
    if horizontal_angle < -threshold:
        return "Right"
    if vertical_angle > threshold:
        return "Up"
    if vertical_angle < -threshold:
        return "Down"
    return "Center"


def get_mouth_state(shape, threshold: float = 0.45):
    """
    threshold: MAR 高于此值判定为张嘴（GUI 可调）
    """
    mouth = shape[MOUTH]
    value = mar(mouth)

    if value > threshold:
        return "Open", value
    return "Closed", value


class SpeakingDetector:

    def __init__(self):
        self.state_history = deque(maxlen=24)

    def update(
        self,
        mouth_state: str,
        motion_threshold: int = 5,
        audio_level: float = 0.0,
        audio_threshold: float = 0.02,
        require_audio: bool = True,
    ) -> str:
        """
        motion_threshold: 最近窗口内 Open/Closed 切换次数达到此值判定嘴部在说话。
        """
        if mouth_state not in ("Open", "Closed"):
            return "Silent"

        self.state_history.append(mouth_state)

        if len(self.state_history) < 6:
            return "Silent"

        transitions = 0
        last_state = self.state_history[0]
        for state in list(self.state_history)[1:]:
            if state != last_state:
                transitions += 1
                last_state = state

        mouth_active = transitions >= motion_threshold
        audio_active = audio_level >= audio_threshold

        if mouth_active and (audio_active or not require_audio):
            return "Speaking"
        return "Silent"
