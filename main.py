import cv2
import json
import time
import os
import sys
import threading
import numpy as np

from PIL import Image, ImageDraw, ImageFont

from core.face_db import FaceDB
from core.behavior import (
    get_eye_state,
    get_gaze_direction,
    get_mouth_state,
    SpeakingDetector
)
from core.audio_input import AudioLevelMonitor
from core.tts_warning import ElevenLabsWarningPlayer
from core.window_capture import capture_window
from gui_panel import AppConfig, FaceXPanel

if getattr(sys, "frozen", False):
    os.chdir(sys._MEIPASS)

# =========================
# 共享配置（GUI ↔ main）
# =========================

config = AppConfig()

# =========================
# 模型
# =========================

yunet = cv2.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    config.score_threshold,      # ← 从 config 读
    config.nms_threshold,
    5000
)

sface = cv2.FaceRecognizerSF.create(
    "models/face_recognition_sface_2021dec.onnx",
    ""
)

def create_facemark_lbf(model_path):
    face_module = getattr(cv2, "face", None)
    create_lbf = getattr(face_module, "createFacemarkLBF", None)
    if create_lbf is None:
        return None, (
            "当前 OpenCV 不支持 LBF 关键点：请安装 "
            "opencv-contrib-python==4.10.0.84"
        )

    model = create_lbf()
    model.loadModel(model_path)
    return model, ""


facemark, facemark_error = create_facemark_lbf("models/lbfmodel.yaml")

# OpenCV model objects are not safe to use from multiple threads at once.
model_lock = threading.RLock()
db_lock = threading.RLock()
face_map_lock = threading.RLock()


def set_yunet_params(detector, score_threshold, nms_threshold):
    if hasattr(detector, "setParams"):
        detector.setParams(
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
        )
        return

    if hasattr(detector, "setScoreThreshold"):
        detector.setScoreThreshold(score_threshold)
    if hasattr(detector, "setNMSThreshold"):
        detector.setNMSThreshold(nms_threshold)

# =========================
# 人脸库
# =========================

db = FaceDB(sface, yunet)
with model_lock, db_lock:
    db.build()
config.face_count = len(db.db)

# =========================
# 中文映射
# =========================

FACE_MAP_PATH = "face_map.json"

with open(FACE_MAP_PATH, "r", encoding="utf-8") as f:
    cn_to_en = json.load(f)

en_to_cn = {v: k for k, v in cn_to_en.items()}

# =========================
# 状态检测
# =========================

speaker = SpeakingDetector()
warning_player = ElevenLabsWarningPlayer()
audio_device = None if config.audio_input_device < 0 else config.audio_input_device
audio_monitor = AudioLevelMonitor(device=audio_device)
_last_audio_input_device = config.audio_input_device
if facemark_error:
    config.enable_behavior = False
    config.behavior_unavailable_reason = facemark_error
    config.status_message = facemark_error

if not audio_monitor.start():
    config.status_message = "麦克风未启用：请安装 sounddevice 或检查输入设备"
    config.audio_status = audio_monitor.error
else:
    config.audio_status = "麦克风已启用"


def run_audio_level_pump():
    global _last_audio_input_device
    while not config.exit_requested:
        audio_input_device = config.audio_input_device
        if audio_input_device != _last_audio_input_device:
            device = None if audio_input_device < 0 else audio_input_device
            if audio_monitor.set_device(device):
                config.audio_status = "麦克风已切换"
            else:
                config.audio_status = audio_monitor.error
            _last_audio_input_device = audio_input_device
        config.audio_level = audio_monitor.level
        if audio_monitor.error:
            config.audio_status = audio_monitor.error
        time.sleep(0.05)


audio_thread = threading.Thread(target=run_audio_level_pump, daemon=True)
audio_thread.start()

# =========================
# 中文绘制
# =========================

font_path = "C:/Windows/Fonts/simhei.ttf"
font_cn = ImageFont.truetype(font_path, 28)


def putTextCN(img, text, pos, color=(0, 255, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(pos, text, font=font_cn, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# =========================
# 注册新人脸辅助函数
# =========================

def register_from_temp(en_name, cn_name):
    """
    从 S 键保存的临时文件注册新脸（GUI 对话框确认后调用）。
    文件已在 GUI 侧重命名为 faces/{en_name}.jpg，此处处理映射和重建。
    """
    global cn_to_en, en_to_cn

    with face_map_lock:
        cn_to_en[cn_name] = en_name
        with open(FACE_MAP_PATH, "w", encoding="utf-8") as f:
            json.dump(cn_to_en, f, ensure_ascii=False, indent=2)
        en_to_cn[en_name] = cn_name

    with model_lock, db_lock:
        db.build()
        config.face_count = len(db.db)
    config.status_message = f"注册成功：{cn_name}"
    print(f"[✓] 已注册 {cn_name}（{en_name}），库中共 {config.face_count} 人")


def capture_pending_face(frame):
    """
    从当前帧裁剪置信度最高的人脸，保存为临时预览图。
    GUI 轮询到 pending_face_path 后会弹窗填写中文名和英文ID。
    """
    h, w = frame.shape[:2]
    with model_lock:
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(frame)

    if faces is None or len(faces) == 0:
        config.capture_error = "未检测到人脸，请调整位置后重试"
        config.status_message = config.capture_error
        return False

    best_face = max(faces, key=lambda f: f[14])
    x, y, fw, fh = map(int, best_face[:4])
    margin_x = int(fw * 0.20)
    margin_y = int(fh * 0.20)
    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(w, x + fw + margin_x)
    y2 = min(h, y + fh + margin_y)
    face_crop = frame[y1:y2, x1:x2]

    os.makedirs("faces", exist_ok=True)
    pending_path = os.path.join("faces", "_pending.jpg")
    if not cv2.imwrite(pending_path, face_crop):
        config.capture_error = "截图保存失败，请检查 faces 目录权限"
        config.status_message = config.capture_error
        return False

    config.pending_face_path = pending_path
    config.capture_error = ""
    config.status_message = "已拍照，请在 GUI 中确认注册信息"
    return True


def resize_to_fit(frame, max_width, max_height):
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return frame

    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 0.999:
        return frame

    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def crop_dark_borders(frame, threshold=10):
    h, w = frame.shape[:2]
    if w < 20 or h < 20:
        return frame

    max_sample_width = 640
    scale = min(max_sample_width / w, 1.0)
    if scale < 1.0:
        sample = cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sample = frame

    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return frame

    inv_scale = 1.0 / scale
    y1 = max(0, int(rows[0] * inv_scale) - 2)
    y2 = min(h, int((rows[-1] + 1) * inv_scale) + 2)
    x1 = max(0, int(cols[0] * inv_scale) - 2)
    x2 = min(w, int((cols[-1] + 1) * inv_scale) + 2)

    if (x2 - x1) < w * 0.98 or (y2 - y1) < h * 0.98:
        return frame[y1:y2, x1:x2]
    return frame


def analyze_frame(frame):
    h, w = frame.shape[:2]
    with model_lock:
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(frame)

    results = []
    if faces is None:
        return results

    for face in faces:
        x, y, fw, fh = map(int, face[:4])
        distance_cm = estimate_face_distance_cm(fw)

        with model_lock:
            aligned = sface.alignCrop(frame, face)
            emb = sface.feature(aligned)
        with db_lock:
            en_name = db.match(emb, threshold=config.match_threshold)
        with face_map_lock:
            cn_name = en_to_cn.get(en_name, en_name)

        eye_state = "Skipped"
        mouth_state = "Skipped"
        speaking_state = "Skipped"
        gaze_direction = "Skipped"
        mar_value = 0.0
        landmarks_shape = None

        if config.enable_behavior and facemark is not None:
            rects = np.array([[x, y, fw, fh]], dtype=np.int32)
            with model_lock:
                ok, landmarks = facemark.fit(frame, rects)

            if ok:
                landmarks_shape = landmarks[0][0]
                eye_state = get_eye_state(
                    landmarks_shape,
                    threshold=config.ear_threshold
                )
                gaze_direction = get_gaze_direction(
                    landmarks_shape,
                    angle_threshold=config.gaze_angle_threshold,
                )
                mouth_state, mar_value = get_mouth_state(
                    landmarks_shape,
                    threshold=config.mar_threshold
                )
                speaking_state = speaker.update(
                    mouth_state,
                    motion_threshold=config.speak_motion,
                    audio_level=audio_monitor.level,
                    audio_threshold=config.audio_threshold,
                    require_audio=config.enable_audio_speech,
                )

        results.append({
            "bbox": (x, y, fw, fh),
            "id": en_name,
            "name": cn_name,
            "eye": eye_state,
            "gaze": gaze_direction,
            "mouth": mouth_state,
            "speaking": speaking_state,
            "mar": mar_value,
            "landmarks": landmarks_shape,
            "distance_cm": distance_cm,
            "behavior_tags": [],
        })

    return results


def estimate_face_distance_cm(face_width_px):
    face_width_px = max(1, int(face_width_px))
    return (
        config.distance_face_width_cm
        * config.distance_focal_px
        / face_width_px
    )


def update_distance_estimate(results):
    if not results:
        config.current_distance_cm = 0.0
        return

    largest = max(results, key=lambda result: result["bbox"][2])
    config.current_distance_cm = largest.get(
        "distance_cm",
        estimate_face_distance_cm(largest["bbox"][2])
    )


def update_recognized_faces(results):
    faces = []
    for result in results:
        face_id = result.get("id", "")
        if not face_id or face_id == "Unknown":
            continue
        faces.append({
            "id": face_id,
            "name": result.get("name", face_id),
            "path": os.path.join("faces", f"{face_id}.jpg"),
        })
    config.recognized_faces = faces
    if config.focus_face_id and not any(
        face["id"] == config.focus_face_id for face in faces
    ):
        config.focus_face_id = ""


def draw_results(frame, results):
    texts = []
    for result in results:
        x, y, fw, fh = result["bbox"]

        landmarks_shape = result["landmarks"]
        if config.show_landmarks and landmarks_shape is not None:
            for p in landmarks_shape:
                cv2.circle(
                    frame,
                    (int(p[0]), int(p[1])),
                    1, (0, 0, 255), -1
                )

        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        draw_gaze_arrow(frame, result["gaze"], x, y, fw, fh)
        texts.append((
            f"{result['name']}  距离:{result['distance_cm']:.0f}cm",
            (x, y - 35),
            (0, 255, 0)
        ))

        if config.enable_behavior:
            behavior_tags = result.get("behavior_tags") or []
            texts.extend([
                (f"眼睛:{result['eye']}", (x, y + fh + 10), (0, 255, 0)),
                (f"嘴巴:{result['mouth']}", (x, y + fh + 40), (0, 255, 0)),
                (f"说话:{result['speaking']}", (x, y + fh + 70), (0, 255, 0)),
            ])
            if behavior_tags:
                texts.append((
                    f"行为:{'/'.join(behavior_tags)}",
                    (x, y + fh + 100),
                    (255, 220, 0),
                ))

    if texts:
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        for text, pos, color in texts:
            draw.text(pos, text, font=font_cn, fill=color)
        frame = cv2.cvtColor(np.asarray(img_pil), cv2.COLOR_RGB2BGR)

    return frame


def draw_gaze_arrow(frame, direction, x, y, fw, fh):
    if direction in ("Skipped", "Center"):
        return

    center = (x + fw - 28, max(24, y - 20))
    length = 24
    offsets = {
        "Left": (-length, 0),
        "Right": (length, 0),
        "Up": (0, -length),
        "Down": (0, length),
    }
    dx, dy = offsets.get(direction, (0, 0))
    end = (center[0] + dx, center[1] + dy)
    cv2.circle(frame, center, 4, (0, 255, 255), -1)
    cv2.arrowedLine(frame, center, end, (0, 255, 255), 3, tipLength=0.35)


def apply_face_focus(frame, results):
    focus_id = config.focus_face_id
    if not focus_id:
        return frame

    target = next(
        (result for result in results if result.get("id") == focus_id),
        None
    )
    if target is None:
        return frame

    h, w = frame.shape[:2]
    x, y, fw, fh = target["bbox"]
    target_aspect = w / max(1, h)

    crop_w = max(fw * 1.15, 1)
    crop_h = max(fh * 1.15, 1)
    if crop_w / crop_h > target_aspect:
        crop_h = crop_w / target_aspect
    else:
        crop_w = crop_h * target_aspect

    crop_w = min(crop_w, w)
    crop_h = min(crop_h, h)
    if crop_w / crop_h > target_aspect:
        crop_w = crop_h * target_aspect
    else:
        crop_h = crop_w / target_aspect

    cx = x + fw / 2
    cy = y + fh / 2
    x1 = int(round(cx - crop_w / 2))
    y1 = int(round(cy - crop_h / 2))
    x1 = max(0, min(x1, w - int(round(crop_w))))
    y1 = max(0, min(y1, h - int(round(crop_h))))
    x2 = min(w, x1 + int(round(crop_w)))
    y2 = min(h, y1 + int(round(crop_h)))

    if x2 <= x1 or y2 <= y1:
        return frame

    crop = frame[y1:y2, x1:x2]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

# =========================
# 启动 GUI（Tkinter 必须在主线程）
# =========================

panel = FaceXPanel(config)
panel.set_registration_callback(register_from_temp)

# =========================
# 捕获主循环
# =========================

def open_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.capture_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.capture_height)
    return camera



def run_capture_loop():
    cap = open_camera(config.camera_index)
    
    print("=" * 50)
    print("      faceX v5.2  (GUI 已启动)")
    print("=" * 50)
    print("请使用 GUI 控制显示、注册、窗口尺寸和退出")
    print()
    
    last_time = time.time()
    _last_score_thresh = config.score_threshold
    _last_nms_thresh   = config.nms_threshold
    _last_capture_width = config.capture_width
    _last_capture_height = config.capture_height
    _last_source_mode = config.source_mode
    _last_source_window_hwnd = config.source_window_hwnd
    _last_camera_index = config.camera_index
    _last_source_error_time = 0.0
    _last_display_size = (config.capture_width, config.capture_height)
    frame_index = 0
    last_results = []
    eye_closed_since = None
    mouth_open_since = None
    eye_closed_counted = False
    mouth_open_counted = False
    gaze_direction_since = None
    gaze_direction_counted = False
    active_gaze_direction = "Center"
    user_behavior_states = {}
    user_behavior_stats = {}
    _last_behavior_reset_token = config.behavior_reset_token
    
    def build_warning_message(face_id, face_name, behavior, count):
        warning_words = dict(config.user_warning_words).get(
            face_id,
            "请立即回到工作状态",
        )
        template = config.warning_prefix_template
        try:
            prefix = template.format(
                name=face_name,
                behavior=behavior,
                count=count,
            )
        except (KeyError, ValueError):
            prefix = f"{face_name}{behavior}，警告{count}次。"
        return f"{prefix}{warning_words}"

    def issue_behavior_warning(face_id, face_name, behavior, stats):
        stats["warning_count"] = int(stats.get("warning_count", 0)) + 1
        if behavior == "睡觉":
            stats["sleep_warning_count"] = int(stats.get("sleep_warning_count", 0)) + 1
            behavior_count = stats["sleep_warning_count"]
        else:
            stats["chat_warning_count"] = int(stats.get("chat_warning_count", 0)) + 1
            behavior_count = stats["chat_warning_count"]
        message = build_warning_message(face_id, face_name, behavior, behavior_count)
        played, reason = warning_player.warn(
            config.elevenlabs_api_key,
            config.elevenlabs_voice_id,
            message,
            key=(face_id, behavior),
            model_id=config.elevenlabs_model_id,
            speed=config.elevenlabs_speed,
            pitch=config.elevenlabs_pitch,
            cache_id=face_id,
        )
        if played:
            config.status_message = f"已语音警告：{message}"
        elif reason and reason != "告警冷却中":
            config.status_message = reason
    
    def update_behavior_counts(results, now):
        nonlocal eye_closed_since, mouth_open_since, _last_behavior_reset_token
        nonlocal eye_closed_counted, mouth_open_counted
        nonlocal gaze_direction_since, gaze_direction_counted, active_gaze_direction

        if config.behavior_reset_token != _last_behavior_reset_token:
            eye_closed_since = None
            mouth_open_since = None
            eye_closed_counted = False
            mouth_open_counted = False
            gaze_direction_since = None
            gaze_direction_counted = False
            active_gaze_direction = "Center"
            user_behavior_states.clear()
            user_behavior_stats.clear()
            config.eye_closed_count = 0
            config.mouth_open_count = 0
            config.gaze_direction_count = 0
            config.per_user_behavior_stats = {}
            _last_behavior_reset_token = config.behavior_reset_token
    
        any_eye_closed = any(result["eye"] == "Closed" for result in results)
        any_mouth_open = any(result["mouth"] == "Open" for result in results)
        gaze_direction = next(
            (
                result["gaze"]
                for result in results
                if result["gaze"] in {"Left", "Right", "Up", "Down"}
            ),
            "Center",
        )
        eye_count_seconds = config.eye_count_seconds
        mouth_count_seconds = config.mouth_count_seconds
    
        if any_eye_closed:
            if eye_closed_since is None:
                eye_closed_since = now
                eye_closed_counted = False
            elif not eye_closed_counted and now - eye_closed_since >= eye_count_seconds:
                config.eye_closed_count += 1
                eye_closed_counted = True
        else:
            eye_closed_since = None
            eye_closed_counted = False
    
        if any_mouth_open:
            if mouth_open_since is None:
                mouth_open_since = now
                mouth_open_counted = False
            elif not mouth_open_counted and now - mouth_open_since >= mouth_count_seconds:
                config.mouth_open_count += 1
                mouth_open_counted = True
        else:
            mouth_open_since = None
            mouth_open_counted = False
    
        if gaze_direction != "Center":
            if active_gaze_direction != gaze_direction:
                active_gaze_direction = gaze_direction
                gaze_direction_since = now
                gaze_direction_counted = False
            elif not gaze_direction_counted and gaze_direction_since is not None and now - gaze_direction_since >= 5.0:
                config.gaze_direction_count += 1
                gaze_direction_counted = True
        else:
            active_gaze_direction = "Center"
            gaze_direction_since = None
            gaze_direction_counted = False

        update_user_behavior_stats(results, now)

    def update_user_behavior_stats(results, now):
        active_ids = set()
        for result in results:
            face_id = result.get("id") or "Unknown"
            if face_id == "Unknown":
                result["behavior_tags"] = []
                continue
            face_name = result.get("name") or face_id
            active_ids.add(face_id)

            state = user_behavior_states.setdefault(face_id, {
                "name": face_name,
                "eye_closed_since": None,
                "sleeping": False,
                "sleep_start": None,
                "last_mouth_state": None,
                "last_mouth_change": None,
                "chat_start": None,
                "chatting": False,
                "sleep_warned": False,
                "chat_warned": False,
            })
            state["name"] = face_name
            stats = user_behavior_stats.setdefault(face_id, {
                "id": face_id,
                "name": face_name,
                "sleep_count": 0,
                "sleep_seconds": 0.0,
                "chat_count": 0,
                "chat_seconds": 0.0,
                "sleeping": False,
                "chatting": False,
                "sleep_progress_seconds": 0.0,
                "chat_progress_seconds": 0.0,
                "sleep_warning_progress_seconds": 0.0,
                "chat_warning_progress_seconds": 0.0,
                "warning_count": 0,
                "sleep_warning_count": 0,
                "chat_warning_count": 0,
            })
            stats["name"] = face_name

            eye_closed = result.get("eye") == "Closed"
            sleep_count_seconds = config.eye_count_seconds
            chat_count_seconds = 20.0
            sleep_warning_seconds = config.sleep_warning_seconds
            chat_warning_seconds = config.chat_warning_seconds
            if eye_closed:
                if state["eye_closed_since"] is None:
                    state["eye_closed_since"] = now
                stats["sleep_progress_seconds"] = max(0.0, now - state["eye_closed_since"])
                stats["sleep_warning_progress_seconds"] = stats["sleep_progress_seconds"]
                if not state["sleeping"] and now - state["eye_closed_since"] >= sleep_count_seconds:
                    state["sleeping"] = True
                    state["sleep_start"] = state["eye_closed_since"]
                    stats["sleep_count"] += 1
                if (
                    not state.get("sleep_warned")
                    and now - state["eye_closed_since"] >= sleep_warning_seconds
                ):
                    state["sleep_warned"] = True
                    issue_behavior_warning(face_id, face_name, "睡觉", stats)
            else:
                if state["sleeping"] and state["sleep_start"] is not None:
                    stats["sleep_seconds"] += max(0.0, now - state["sleep_start"])
                state["eye_closed_since"] = None
                state["sleeping"] = False
                state["sleep_start"] = None
                state["sleep_warned"] = False
                stats["sleep_progress_seconds"] = 0.0
                stats["sleep_warning_progress_seconds"] = 0.0

            mouth_state = result.get("mouth")
            if mouth_state in {"Open", "Closed"}:
                if state["last_mouth_state"] is None:
                    state["last_mouth_state"] = mouth_state
                    state["last_mouth_change"] = now
                    state["chat_start"] = None
                elif mouth_state != state["last_mouth_state"]:
                    gap = now - (state["last_mouth_change"] or now)
                    if gap <= 3.0:
                        if state["chat_start"] is None:
                            state["chat_start"] = state["last_mouth_change"]
                        if not state["chatting"] and now - state["chat_start"] >= chat_count_seconds:
                            state["chatting"] = True
                            stats["chat_count"] += 1
                        if (
                            not state.get("chat_warned")
                            and now - state["chat_start"] >= chat_warning_seconds
                        ):
                            state["chat_warned"] = True
                            issue_behavior_warning(face_id, face_name, "闲聊", stats)
                    else:
                        if state["chatting"] and state["chat_start"] is not None:
                            stats["chat_seconds"] += max(0.0, now - state["chat_start"])
                        state["chat_start"] = None
                        state["chatting"] = False
                        state["chat_warned"] = False
                    state["last_mouth_state"] = mouth_state
                    state["last_mouth_change"] = now
                elif (
                    state["last_mouth_change"] is not None
                    and now - state["last_mouth_change"] > 3.0
                ):
                    if state["chatting"] and state["chat_start"] is not None:
                        stats["chat_seconds"] += max(0.0, now - state["chat_start"])
                    state["chat_start"] = None
                    state["chatting"] = False
                    state["chat_warned"] = False
                    stats["chat_warning_progress_seconds"] = 0.0
            else:
                if state["chatting"] and state["chat_start"] is not None:
                    stats["chat_seconds"] += max(0.0, now - state["chat_start"])
                state["last_mouth_state"] = None
                state["last_mouth_change"] = None
                state["chat_start"] = None
                state["chatting"] = False
                state["chat_warned"] = False
                stats["chat_warning_progress_seconds"] = 0.0

            stats["sleeping"] = state["sleeping"]
            stats["chatting"] = state["chatting"]
            stats["chat_progress_seconds"] = (
                max(0.0, now - state["chat_start"])
                if state["chat_start"] is not None
                else 0.0
            )
            stats["chat_warning_progress_seconds"] = stats["chat_progress_seconds"]
            stats["sleep_current_seconds"] = (
                max(0.0, now - state["sleep_start"])
                if state["sleeping"] and state["sleep_start"] is not None
                else 0.0
            )
            stats["chat_current_seconds"] = (
                max(0.0, now - state["chat_start"])
                if state["chatting"] and state["chat_start"] is not None
                else 0.0
            )
            result["behavior_tags"] = []
            if state["sleeping"]:
                result["behavior_tags"].append("睡觉")
            if state["chatting"]:
                result["behavior_tags"].append("闲聊")

        for face_id, state in list(user_behavior_states.items()):
            if face_id in active_ids:
                continue
            stats = user_behavior_stats.get(face_id)
            if stats is not None:
                if state.get("sleeping") and state.get("sleep_start") is not None:
                    stats["sleep_seconds"] += max(0.0, now - state["sleep_start"])
                if state.get("chatting") and state.get("chat_start") is not None:
                    stats["chat_seconds"] += max(0.0, now - state["chat_start"])
                stats["sleeping"] = False
                stats["chatting"] = False
                stats["sleep_current_seconds"] = 0.0
                stats["chat_current_seconds"] = 0.0
                stats["sleep_progress_seconds"] = 0.0
                stats["chat_progress_seconds"] = 0.0
                stats["sleep_warning_progress_seconds"] = 0.0
                stats["chat_warning_progress_seconds"] = 0.0
            del user_behavior_states[face_id]

        config.per_user_behavior_stats = user_behavior_stats
    
    while True:
    
        if config.exit_requested:
            break
    
        source_mode = config.source_mode
        source_window_hwnd = config.source_window_hwnd
        camera_index = config.camera_index
    
        if source_mode != _last_source_mode:
            _last_source_mode = source_mode
            if source_mode == "camera":
                if not cap.isOpened():
                    cap = open_camera(camera_index)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.capture_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.capture_height)
                config.status_message = f"捕获源：摄像头 {camera_index}"
            elif source_mode == "window":
                config.status_message = "捕获源：窗口"
    
        if camera_index != _last_camera_index:
            _last_camera_index = camera_index
            if cap.isOpened():
                cap.release()
            if source_mode == "camera":
                cap = open_camera(camera_index)
                if cap.isOpened():
                    config.status_message = f"已切换摄像头：{camera_index}"
                else:
                    config.status_message = f"摄像头 {camera_index} 打开失败，请尝试其他编号"
            else:
                config.status_message = f"已选择摄像头：{camera_index}"
    
        if source_window_hwnd != _last_source_window_hwnd:
            _last_source_window_hwnd = source_window_hwnd
            config.status_message = "已切换窗口捕获源"
    
        if source_mode == "window":
            if cap.isOpened():
                cap.release()
            frame = capture_window(source_window_hwnd)
            if frame is None:
                now = time.time()
                if now - _last_source_error_time > 1.0:
                    config.status_message = "窗口捕获失败，请刷新并重新选择窗口"
                    _last_source_error_time = now
                time.sleep(0.03)
                continue
            frame = crop_dark_borders(frame)
            frame = resize_to_fit(frame, config.capture_width, config.capture_height)
        else:
            if not cap.isOpened():
                cap = open_camera(camera_index)
                if not cap.isOpened():
                    config.status_message = f"摄像头 {camera_index} 打开失败，请尝试其他编号"
                    time.sleep(0.03)
                    continue
            ret, frame = cap.read()
            if not ret:
                config.status_message = f"摄像头 {camera_index} 读取失败，请尝试其他编号"
                time.sleep(0.03)
                continue
            if config.camera_mirror:
                frame = cv2.flip(frame, 1)
    
        now  = time.time()
        fps  = 1.0 / max(now - last_time, 1e-6)
        last_time = now
        config.audio_level = audio_monitor.level
    
        # ── 同步 YuNet 参数（仅在变化时重建）──
        st = config.score_threshold
        nt = config.nms_threshold
        if st != _last_score_thresh or nt != _last_nms_thresh:
            with model_lock:
                set_yunet_params(yunet, st, nt)
            _last_score_thresh = st
            _last_nms_thresh   = nt
    
        cw = config.capture_width
        ch = config.capture_height
        if cw != _last_capture_width or ch != _last_capture_height:
            if source_mode == "camera" and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cw)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ch)
            _last_capture_width = cw
            _last_capture_height = ch
            if source_mode == "camera":
                config.status_message = f"捕获尺寸已设置为 {cw}x{ch}"
            else:
                config.status_message = f"窗口源最大处理尺寸已设置为 {cw}x{ch}"
    
        display_size = (frame.shape[1], frame.shape[0])
        if display_size != _last_display_size:
            _last_display_size = display_size
    
        if config.capture_request:
            config.capture_request = False
            capture_pending_face(frame.copy())
    
        interval = max(1, config.analysis_interval)
        if frame_index % interval == 0:
            last_results = analyze_frame(frame)
            update_distance_estimate(last_results)
            update_recognized_faces(last_results)
            update_behavior_counts(last_results, now)
        frame_index += 1
    
        frame = draw_results(frame, last_results)
        frame = apply_face_focus(frame, last_results)
    
        # ── FPS ──
        cv2.putText(frame, f"FPS:{fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
        config.video_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        time.sleep(0.001)
    
    config.exit_requested = True
    audio_monitor.stop()
    cap.release()


capture_thread = threading.Thread(
    target=run_capture_loop,
    name="OpenCVCapture",
    daemon=False,
)
capture_thread.start()

try:
    panel.run()
finally:
    config.exit_requested = True
    if capture_thread.is_alive():
        capture_thread.join(timeout=3.0)
