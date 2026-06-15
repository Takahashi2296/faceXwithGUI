"""
faceX v5.2 - GUI 控制面板
使用 tkinter 提供参数调节 + 新人脸注册功能
与 main.py 通过共享的 AppConfig 对象通信
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import ctypes
import threading
import os
import re
import json
from PIL import Image, ImageTk

from core.audio_input import audio_backend_status, list_audio_devices
from core.tts_warning import (
    ElevenLabsWarningPlayer,
    fetch_elevenlabs_models,
    fetch_elevenlabs_voices,
)
from core.window_capture import list_windows


try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class AppConfig:
    SETTINGS_PATH = "config.json"
    PERSISTED_FIELDS = {
        "_score_threshold": "score_threshold",
        "_nms_threshold": "nms_threshold",
        "_match_threshold": "match_threshold",
        "_ear_threshold": "ear_threshold",
        "_mar_threshold": "mar_threshold",
        "_eye_count_seconds": "eye_count_seconds",
        "_mouth_count_seconds": "mouth_count_seconds",
        "_gaze_angle_threshold": "gaze_angle_threshold",
        "_speak_motion": "speak_motion",
        "_enable_audio_speech": "enable_audio_speech",
        "_audio_threshold": "audio_threshold",
        "_analysis_interval": "analysis_interval",
        "_enable_behavior": "enable_behavior",
        "_show_landmarks": "show_landmarks",
        "_source_mode": "source_mode",
        "_source_window_hwnd": "source_window_hwnd",
        "_camera_index": "camera_index",
        "_camera_mirror": "camera_mirror",
        "_capture_width": "capture_width",
        "_capture_height": "capture_height",
        "_window_mode": "window_mode",
        "_window_width": "window_width",
        "_window_height": "window_height",
        "_panel_width": "panel_width",
        "_audio_input_device": "audio_input_device",
        "_audio_output_device": "audio_output_device",
        "_distance_face_width_cm": "distance_face_width_cm",
        "_distance_focal_px": "distance_focal_px",
        "_chat_warning_seconds": "chat_warning_seconds",
        "_sleep_warning_seconds": "sleep_warning_seconds",
        "_elevenlabs_api_key": "elevenlabs_api_key",
        "_elevenlabs_model_id": "elevenlabs_model_id",
        "_elevenlabs_voice_id": "elevenlabs_voice_id",
        "_elevenlabs_speed": "elevenlabs_speed",
        "_elevenlabs_pitch": "elevenlabs_pitch",
        "_warning_prefix_template": "warning_prefix_template",
        "_user_warning_words": "user_warning_words",
        "_language": "language",
    }

    """线程安全的共享配置对象，main.py 读取这里的参数"""

    def __init__(self):
        self._lock = threading.Lock()

        # ── YuNet 检测参数 ──
        self._score_threshold = 0.6
        self._nms_threshold = 0.3

        # ── 人脸识别阈值 ──
        self._match_threshold = 0.25

        # ── 行为检测阈值 ──
        self._ear_threshold = 0.20   # 闭眼 EAR
        self._mar_threshold = 0.45   # 张嘴 MAR
        self._eye_count_seconds = 3.0
        self._mouth_count_seconds = 2.0
        self._gaze_angle_threshold = 12.0
        self._speak_motion = 5       # 说话判定帧数
        self._enable_audio_speech = True
        self._audio_threshold = 0.02
        self._analysis_interval = 3
        self._enable_behavior = True

        # ── 显示控制 ──
        self._show_landmarks = True
        self._exit_requested = False

        # ── 注册队列 ──
        # GUI 点击拍照时置 True，main.py 捕获一帧保存为 _pending.jpg
        self._capture_request = False

        # ── S 键注册信号
        self._pending_face_path = None
        self._capture_error = ""

        # ── 摄像头/显示窗口尺寸 ──
        self._source_mode = "camera"
        self._source_window_hwnd = 0
        self._camera_index = 0
        self._camera_mirror = False
        self._capture_width = 640
        self._capture_height = 480
        self._window_mode = "windowed"
        self._window_width = 1080
        self._window_height = 720
        self._panel_width = 520
        self._audio_input_device = -1
        self._audio_output_device = -1
        self._distance_face_width_cm = 16.0
        self._distance_focal_px = 700.0
        self._chat_warning_seconds = 30.0
        self._sleep_warning_seconds = 40.0
        self._elevenlabs_api_key = ""
        self._elevenlabs_model_id = "eleven_multilingual_v2"
        self._elevenlabs_voice_id = "21m00Tcm4TlvDq8ikWAM"
        self._elevenlabs_speed = 1.0
        self._elevenlabs_pitch = 1.0
        self._warning_prefix_template = "{name}{behavior}，警告{count}次。"
        self._user_warning_words = {}
        self._language = "zh"
        self._focus_face_id = ""

        # ── 状态反馈（main.py 写，GUI 读）──
        self.status_message = ""
        self.face_count = 0
        self.eye_closed_count = 0
        self.mouth_open_count = 0
        self.gaze_direction_count = 0
        self.audio_level = 0.0
        self.audio_status = ""
        self.current_distance_cm = 0.0
        self.current_recognized_faces = []
        self.behavior_stats = {}
        self.behavior_reset_token = 0
        self.behavior_unavailable_reason = ""
        self._video_frame = None
        self._load_settings()

    # ---------- 属性读写（加锁） ----------

    def _get(self, attr):
        with self._lock:
            return getattr(self, attr)

    def _set(self, attr, value):
        with self._lock:
            setattr(self, attr, value)
        if attr in self.PERSISTED_FIELDS:
            self._save_settings()

    def _load_settings(self):
        if not os.path.exists(self.SETTINGS_PATH):
            return
        try:
            with open(self.SETTINGS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return

        for attr, key in self.PERSISTED_FIELDS.items():
            if key in data:
                setattr(self, attr, data[key])
        self._window_width = max(1080, min(3840, int(self._window_width)))
        self._window_height = max(720, min(2560, int(self._window_height)))
        self._panel_width = max(360, min(1000, int(self._panel_width)))
        if self._language not in {"zh", "ja"}:
            self._language = "zh"

    def _save_settings(self):
        try:
            data = {
                key: getattr(self, attr)
                for attr, key in self.PERSISTED_FIELDS.items()
            }
            with open(self.SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    @property
    def score_threshold(self): return self._get("_score_threshold")
    @score_threshold.setter
    def score_threshold(self, v): self._set("_score_threshold", v)

    @property
    def nms_threshold(self): return self._get("_nms_threshold")
    @nms_threshold.setter
    def nms_threshold(self, v): self._set("_nms_threshold", v)

    @property
    def match_threshold(self): return self._get("_match_threshold")
    @match_threshold.setter
    def match_threshold(self, v): self._set("_match_threshold", v)

    @property
    def ear_threshold(self): return self._get("_ear_threshold")
    @ear_threshold.setter
    def ear_threshold(self, v): self._set("_ear_threshold", v)

    @property
    def mar_threshold(self): return self._get("_mar_threshold")
    @mar_threshold.setter
    def mar_threshold(self, v): self._set("_mar_threshold", v)

    @property
    def eye_count_seconds(self): return self._get("_eye_count_seconds")
    @eye_count_seconds.setter
    def eye_count_seconds(self, v): self._set("_eye_count_seconds", max(0.1, float(v)))

    @property
    def mouth_count_seconds(self): return self._get("_mouth_count_seconds")
    @mouth_count_seconds.setter
    def mouth_count_seconds(self, v): self._set("_mouth_count_seconds", max(0.1, float(v)))

    @property
    def gaze_angle_threshold(self): return self._get("_gaze_angle_threshold")
    @gaze_angle_threshold.setter
    def gaze_angle_threshold(self, v): self._set("_gaze_angle_threshold", max(1.0, float(v)))

    @property
    def speak_motion(self): return self._get("_speak_motion")
    @speak_motion.setter
    def speak_motion(self, v): self._set("_speak_motion", v)

    @property
    def enable_audio_speech(self): return self._get("_enable_audio_speech")
    @enable_audio_speech.setter
    def enable_audio_speech(self, v): self._set("_enable_audio_speech", bool(v))

    @property
    def audio_threshold(self): return self._get("_audio_threshold")
    @audio_threshold.setter
    def audio_threshold(self, v): self._set("_audio_threshold", max(0.001, float(v)))

    @property
    def analysis_interval(self): return self._get("_analysis_interval")
    @analysis_interval.setter
    def analysis_interval(self, v): self._set("_analysis_interval", max(1, int(v)))

    @property
    def enable_behavior(self): return self._get("_enable_behavior")
    @enable_behavior.setter
    def enable_behavior(self, v): self._set("_enable_behavior", bool(v))

    @property
    def show_landmarks(self): return self._get("_show_landmarks")
    @show_landmarks.setter
    def show_landmarks(self, v): self._set("_show_landmarks", v)

    @property
    def exit_requested(self): return self._get("_exit_requested")
    @exit_requested.setter
    def exit_requested(self, v): self._set("_exit_requested", bool(v))

    @property
    def capture_request(self): return self._get("_capture_request")
    @capture_request.setter
    def capture_request(self, v): self._set("_capture_request", v)

    @property
    def pending_face_path(self): return self._get("_pending_face_path")
    @pending_face_path.setter
    def pending_face_path(self, v): self._set("_pending_face_path", v)

    @property
    def capture_error(self): return self._get("_capture_error")
    @capture_error.setter
    def capture_error(self, v): self._set("_capture_error", v)

    @property
    def capture_width(self): return self._get("_capture_width")
    @capture_width.setter
    def capture_width(self, v): self._set("_capture_width", max(400, min(3840, int(v))))

    @property
    def capture_height(self): return self._get("_capture_height")
    @capture_height.setter
    def capture_height(self, v): self._set("_capture_height", max(400, min(2560, int(v))))

    @property
    def window_mode(self): return self._get("_window_mode")
    @window_mode.setter
    def window_mode(self, v):
        mode = str(v)
        self._set("_window_mode", mode if mode in {"windowed", "borderless_fullscreen"} else "windowed")

    @property
    def window_width(self): return self._get("_window_width")
    @window_width.setter
    def window_width(self, v): self._set("_window_width", max(1080, min(3840, int(v))))

    @property
    def window_height(self): return self._get("_window_height")
    @window_height.setter
    def window_height(self, v): self._set("_window_height", max(720, min(2560, int(v))))

    @property
    def panel_width(self): return self._get("_panel_width")
    @panel_width.setter
    def panel_width(self, v): self._set("_panel_width", max(360, min(1000, int(v))))

    @property
    def audio_input_device(self): return self._get("_audio_input_device")
    @audio_input_device.setter
    def audio_input_device(self, v): self._set("_audio_input_device", int(v))

    @property
    def audio_output_device(self): return self._get("_audio_output_device")
    @audio_output_device.setter
    def audio_output_device(self, v): self._set("_audio_output_device", int(v))

    @property
    def source_mode(self): return self._get("_source_mode")
    @source_mode.setter
    def source_mode(self, v): self._set("_source_mode", v)

    @property
    def source_window_hwnd(self): return self._get("_source_window_hwnd")
    @source_window_hwnd.setter
    def source_window_hwnd(self, v): self._set("_source_window_hwnd", int(v))

    @property
    def camera_index(self): return self._get("_camera_index")
    @camera_index.setter
    def camera_index(self, v): self._set("_camera_index", max(0, int(v)))

    @property
    def camera_mirror(self): return self._get("_camera_mirror")
    @camera_mirror.setter
    def camera_mirror(self, v): self._set("_camera_mirror", bool(v))

    @property
    def distance_face_width_cm(self): return self._get("_distance_face_width_cm")
    @distance_face_width_cm.setter
    def distance_face_width_cm(self, v): self._set("_distance_face_width_cm", max(1.0, float(v)))

    @property
    def distance_focal_px(self): return self._get("_distance_focal_px")
    @distance_focal_px.setter
    def distance_focal_px(self, v): self._set("_distance_focal_px", max(1.0, float(v)))

    @property
    def chat_warning_seconds(self): return self._get("_chat_warning_seconds")
    @chat_warning_seconds.setter
    def chat_warning_seconds(self, v): self._set("_chat_warning_seconds", max(1.0, float(v)))

    @property
    def sleep_warning_seconds(self): return self._get("_sleep_warning_seconds")
    @sleep_warning_seconds.setter
    def sleep_warning_seconds(self, v): self._set("_sleep_warning_seconds", max(1.0, float(v)))

    @property
    def elevenlabs_api_key(self): return self._get("_elevenlabs_api_key")
    @elevenlabs_api_key.setter
    def elevenlabs_api_key(self, v): self._set("_elevenlabs_api_key", str(v or "").strip())

    @property
    def elevenlabs_model_id(self): return self._get("_elevenlabs_model_id")
    @elevenlabs_model_id.setter
    def elevenlabs_model_id(self, v): self._set("_elevenlabs_model_id", str(v or "").strip())

    @property
    def elevenlabs_voice_id(self): return self._get("_elevenlabs_voice_id")
    @elevenlabs_voice_id.setter
    def elevenlabs_voice_id(self, v): self._set("_elevenlabs_voice_id", str(v or "").strip())

    @property
    def elevenlabs_speed(self): return self._get("_elevenlabs_speed")
    @elevenlabs_speed.setter
    def elevenlabs_speed(self, v): self._set("_elevenlabs_speed", max(0.7, min(1.2, float(v))))

    @property
    def elevenlabs_pitch(self): return self._get("_elevenlabs_pitch")
    @elevenlabs_pitch.setter
    def elevenlabs_pitch(self, v): self._set("_elevenlabs_pitch", max(0.75, min(1.35, float(v))))

    @property
    def warning_prefix_template(self): return self._get("_warning_prefix_template")
    @warning_prefix_template.setter
    def warning_prefix_template(self, v):
        value = str(v or "").strip() or "{name}{behavior}，警告{count}次。"
        self._set("_warning_prefix_template", value)

    @property
    def user_warning_words(self): return self._get("_user_warning_words")
    @user_warning_words.setter
    def user_warning_words(self, v): self._set("_user_warning_words", dict(v or {}))

    @property
    def language(self): return self._get("_language")
    @language.setter
    def language(self, v):
        value = str(v or "zh")
        self._set("_language", value if value in {"zh", "ja"} else "zh")

    @property
    def focus_face_id(self): return self._get("_focus_face_id")
    @focus_face_id.setter
    def focus_face_id(self, v): self._set("_focus_face_id", str(v or ""))

    @property
    def recognized_faces(self): return self._get("current_recognized_faces")
    @recognized_faces.setter
    def recognized_faces(self, v): self._set("current_recognized_faces", list(v or []))

    @property
    def per_user_behavior_stats(self): return self._get("behavior_stats")
    @per_user_behavior_stats.setter
    def per_user_behavior_stats(self, v): self._set("behavior_stats", dict(v or {}))

    @property
    def video_frame(self): return self._get("_video_frame")
    @video_frame.setter
    def video_frame(self, v): self._set("_video_frame", v)


# ══════════════════════════════════════════
#  GUI 主体
# ══════════════════════════════════════════

class FaceXPanel:

    # ── 配色方案（深色科技感，呼应人脸识别主题）──
    BG        = "#0f1117"
    PANEL     = "#1a1d27"
    ACCENT    = "#00d4aa"        # 青绿高亮
    ACCENT2   = "#7c6af7"        # 紫色次重点
    TEXT      = "#e8eaf0"
    TEXT_DIM  = "#6b7280"
    BORDER    = "#2d3148"
    DANGER    = "#ff5c5c"
    SUCCESS   = "#4ade80"

    UI_FONT = "Microsoft YaHei UI"

    FONT_TITLE  = (UI_FONT, 11, "bold")
    FONT_LABEL  = (UI_FONT, 9)
    FONT_SMALL  = (UI_FONT, 8)
    FONT_MONO   = ("Consolas", 9)

    LANGUAGES = {
        "zh": "中文",
        "ja": "日本語",
    }

    I18N = {
        "zh": {
            "window_title": "faceX v5.2 · 控制面板",
            "collapse_panel": "折叠面板",
            "expand_panel": "展开面板",
            "waiting_video": "等待视频帧...",
            "section_language": "语言",
            "language_label": "界面语言",
            "language_hint": "  切换后面板文字会立即更新，并自动保存到配置文件",
            "section_source": "捕获源",
            "source_camera": "摄像头",
            "source_window": "窗口",
            "camera_index": "摄像头编号",
            "switch_camera": "切换摄像头",
            "mirror_camera": "镜像翻转摄像头画面",
            "refresh_windows": "刷新窗口列表",
            "use_selected_window": "使用选中窗口",
            "source_hint": "  选择窗口源后会抓取该窗口画面；最小化或受保护窗口可能无法捕获",
            "section_detection": "人脸检测  YuNet",
            "score_threshold": "置信度阈值",
            "nms_threshold": "NMS 阈值",
            "detection_hint": "  置信度↑ → 减少误检；NMS↑ → 允许更多重叠框",
            "section_recognition": "人脸识别  SFace",
            "match_threshold": "匹配阈值",
            "recognition_hint": "  阈值↑ → 更严格，陌生人更难被误识别为已知人",
            "section_behavior": "行为检测  LBF",
            "ear_threshold": "闭眼 EAR",
            "mar_threshold": "张嘴 MAR",
            "ear_hint": "  EAR 越小越容易判定闭眼；如果闭眼漏检，提高闭眼 EAR；如果睁眼误判闭眼，降低闭眼 EAR",
            "mar_hint": "  MAR 越小越容易判定张嘴；如果张嘴漏检，降低张嘴 MAR；如果闭嘴误判张嘴，提高张嘴 MAR",
            "eye_seconds": "闭眼计时秒",
            "mouth_seconds": "张嘴计时秒",
            "gaze_angle": "视线角度阈值",
            "mouth_switch": "嘴巴切换次数",
            "mic_threshold": "麦克风阈值",
            "mic_input": "麦克风输入",
            "audio_output": "音频输出",
            "audio_level": "声音大小",
            "default_device": "默认设备",
            "no_device": "未发现可用设备",
            "audio_speech": "结合麦克风声音判断说话",
            "eye_count": "闭眼次数",
            "mouth_count": "张嘴次数",
            "gaze_count": "视线方向次数",
            "speech_hint": "  说话需要最近窗口内连续张嘴/闭嘴切换，并且麦克风声音超过阈值",
            "chat_warning_seconds": "闲聊警告秒",
            "sleep_warning_seconds": "睡觉警告秒",
            "warning_prefix": "警告前缀",
            "tokens_label": "变量：",
            "token_name": "姓名",
            "token_behavior": "行为",
            "token_count": "该行为第几次警告",
            "voice_model": "发声模型",
            "voice": "音色",
            "voice_speed": "播放速度",
            "voice_pitch": "音调高低",
            "fetch_voice_options": "获取模型与音色",
            "user_warning_words": "用户警告词",
            "no_registered_users": "暂无已注册用户",
            "default_warning_words": "请立即回到工作状态",
            "test_playback": "测试播放",
            "reset_stats": "重置统计",
            "export_txt": "导出TXT",
            "warning_hint": "  前缀支持 {name}、{behavior}、{count}，后面会自动拼接该用户警告词",
            "section_performance": "性能控制",
            "analysis_interval": "分析间隔帧",
            "enable_behavior": "启用关键点 / 行为分析",
            "behavior_unavailable": "  行为分析不可用：{reason}",
            "performance_hint": "  分析间隔越大越流畅；关闭关键点 / 行为分析会显著提升 FPS",
            "section_display": "显示控制",
            "window_mode": "窗口模式",
            "windowed": "窗口化",
            "fullscreen": "无边框全屏",
            "fixed_size": "固定大小",
            "show_landmarks": "显示 68 关键点",
            "section_capture": "处理 / 预览尺寸",
            "width": "宽度",
            "height": "高度",
            "face_width_cm": "脸宽校准cm",
            "focal_px": "焦距校准px",
            "capture_hint": "  处理尺寸会随左侧预览区域自动调整；手动范围为 400x400 到 3840x2560",
            "distance_hint": "  测距为单目估算：距离 = 脸宽校准cm × 焦距校准px / 人脸框宽度px",
            "section_face_focus": "人脸聚焦",
            "no_focused_faces": "当前画面未识别到已注册人脸",
            "section_register": "注册新人脸",
            "register_hint": "  先拍照预览，再填写中文名和英文ID确认保存",
            "take_photo": "📷  拍照",
            "section_status": "运行状态",
            "face_db_size": "人脸库大小",
            "distance": "距离",
            "gaze_short": "视线次数",
            "waiting_connection": "等待连接…",
            "exit_program": "退出程序",
            "running": "运行中",
            "no_behavior_stats": "暂无睡觉 / 闲聊统计",
            "export_stats_title": "导出行为统计",
            "export_heading": "faceX 行为统计",
            "export_rule_stats": "统计规则：睡觉=连续闭眼超过{eye_seconds:.0f}秒；闲聊=连续张嘴/闭嘴超过20秒，切换间隔不超过3秒",
            "export_rule_warning": "警告规则：睡觉警告={sleep_seconds:.0f}秒；闲聊警告={chat_seconds:.0f}秒",
            "export_failed": "导出失败",
            "status_stats_reset": "行为统计已重置",
            "status_stats_exported": "行为统计已导出：{path}",
            "status_window_size": "窗口大小：{width}x{height}",
            "status_capture_size": "处理尺寸自动调整为 {width}x{height}",
            "status_landmarks_on": "关键点显示：开",
            "status_landmarks_off": "关键点显示：关",
            "status_device": "{label}：{value}",
            "status_switch_camera": "正在切换到摄像头 {index}",
            "status_window_refreshed": "已刷新窗口列表：{count} 个",
            "status_no_windows": "未找到可捕获窗口",
            "status_source": "捕获源：{title}",
            "status_focus_all": "已恢复全画面",
            "status_focus": "聚焦：{face_id}",
            "status_exiting": "正在退出...",
            "warn_title": "提示",
            "warn_camera_index": "请输入有效的摄像头编号",
            "warn_select_window": "请先选择一个窗口",
            "voice_no_api_key": "请先填写 API Key",
            "voice_fetching": "获取中...",
            "voice_fetch_failed": "获取失败：{error}",
            "voice_fetched": "已获取 {models} 个模型 / {voices} 个音色",
            "voice_test_playing": "测试播放：{name}",
            "voice_test_failed": "测试播放失败",
            "behavior_sleeping": "睡觉中",
            "behavior_chatting": "闲聊中",
            "behavior_line": "{name}: 睡觉 {sleep_count}次/{sleep_total}，闲聊 {chat_count}次/{chat_total}，警告 {warning_count}次，统计进度 睡{sleep_count_progress:.0f}/{sleep_count_limit:.0f}s 聊{chat_count_progress:.0f}/{chat_count_limit:.0f}s，警告进度 睡{sleep_warning_progress:.0f}/{sleep_limit:.0f}s 聊{chat_warning_progress:.0f}/{chat_limit:.0f}s{suffix}",
            "register_capturing": "⏳ 正在捕获下一帧…",
            "register_timeout": "⚠ 超时，请确认摄像头正常运行",
            "register_ready": "已拍照，请确认保存信息",
            "register_dialog_title": "注册新人脸",
            "register_question": "此人为谁？",
            "register_id": "英文ID（文件名）",
            "register_name": "中文名",
            "register_confirm": "确认注册",
            "cancel": "取消",
            "warn_enter_id": "请输入英文ID",
            "warn_enter_name": "请输入中文名",
            "warn_invalid_id": "英文ID只能包含字母、数字、下划线、连字符",
            "error_title": "错误",
            "error_save_file": "文件保存失败: {error}",
            "register_done": "✓ 已注册 {name}（{id}）",
            "warning_behavior_chat": "闲聊",
            "fallback_warning_prefix": "{name}{behavior}，警告{count}次。",
        },
        "ja": {
            "window_title": "faceX v5.2 · コントロールパネル",
            "collapse_panel": "パネルを折りたたむ",
            "expand_panel": "パネルを開く",
            "waiting_video": "映像フレーム待機中...",
            "section_language": "言語",
            "language_label": "表示言語",
            "language_hint": "  切り替えるとパネルの表示がすぐ更新され、設定ファイルに保存されます",
            "section_source": "キャプチャ元",
            "source_camera": "カメラ",
            "source_window": "ウィンドウ",
            "camera_index": "カメラ番号",
            "switch_camera": "カメラを切替",
            "mirror_camera": "カメラ映像を左右反転",
            "refresh_windows": "ウィンドウ一覧を更新",
            "use_selected_window": "選択ウィンドウを使用",
            "source_hint": "  ウィンドウ元を選ぶとその画面を取得します。最小化または保護されたウィンドウは取得できない場合があります",
            "section_detection": "顔検出  YuNet",
            "score_threshold": "信頼度しきい値",
            "nms_threshold": "NMS しきい値",
            "detection_hint": "  信頼度↑ → 誤検出を減らします。NMS↑ → 重なった枠をより多く残します",
            "section_recognition": "顔認識  SFace",
            "match_threshold": "照合しきい値",
            "recognition_hint": "  しきい値↑ → より厳密になり、未知の人を登録済み人物と誤認しにくくなります",
            "section_behavior": "行動検出  LBF",
            "ear_threshold": "閉眼 EAR",
            "mar_threshold": "開口 MAR",
            "ear_hint": "  EAR が小さいほど閉眼判定されやすくなります。閉眼を見逃す場合は EAR を上げ、開眼を閉眼と誤判定する場合は下げます",
            "mar_hint": "  MAR が小さいほど開口判定されやすくなります。開口を見逃す場合は MAR を下げ、閉口を開口と誤判定する場合は上げます",
            "eye_seconds": "閉眼計測秒",
            "mouth_seconds": "開口計測秒",
            "gaze_angle": "視線角度しきい値",
            "mouth_switch": "口の切替回数",
            "mic_threshold": "マイクしきい値",
            "mic_input": "マイク入力",
            "audio_output": "音声出力",
            "audio_level": "音量",
            "default_device": "既定のデバイス",
            "no_device": "利用可能なデバイスが見つかりません",
            "audio_speech": "マイク音声も使って発話を判定",
            "eye_count": "閉眼回数",
            "mouth_count": "開口回数",
            "gaze_count": "視線方向回数",
            "speech_hint": "  発話判定には直近ウィンドウ内で口の開閉が連続して切り替わり、マイク音量がしきい値を超える必要があります",
            "chat_warning_seconds": "雑談警告秒",
            "sleep_warning_seconds": "居眠り警告秒",
            "warning_prefix": "警告プレフィックス",
            "tokens_label": "変数:",
            "token_name": "名前",
            "token_behavior": "行動",
            "token_count": "この行動の警告回数",
            "voice_model": "音声モデル",
            "voice": "声",
            "voice_speed": "再生速度",
            "voice_pitch": "ピッチ",
            "fetch_voice_options": "モデルと声を取得",
            "user_warning_words": "ユーザー別警告文",
            "no_registered_users": "登録済みユーザーはいません",
            "default_warning_words": "すぐに作業へ戻ってください",
            "test_playback": "テスト再生",
            "reset_stats": "統計をリセット",
            "export_txt": "TXTを書き出し",
            "warning_hint": "  プレフィックスは {name}、{behavior}、{count} に対応し、その後ろにユーザー別警告文を自動で追加します",
            "section_performance": "性能制御",
            "analysis_interval": "解析間隔フレーム",
            "enable_behavior": "ランドマーク / 行動解析を有効化",
            "behavior_unavailable": "  行動解析は利用できません: {reason}",
            "performance_hint": "  解析間隔を大きくすると滑らかになります。ランドマーク / 行動解析を切ると FPS が大きく向上します",
            "section_display": "表示設定",
            "window_mode": "ウィンドウモード",
            "windowed": "ウィンドウ表示",
            "fullscreen": "枠なしフルスクリーン",
            "fixed_size": "固定サイズ",
            "show_landmarks": "68 ランドマークを表示",
            "section_capture": "処理 / プレビューサイズ",
            "width": "幅",
            "height": "高さ",
            "face_width_cm": "顔幅補正cm",
            "focal_px": "焦点距離補正px",
            "capture_hint": "  処理サイズは左側のプレビュー領域に合わせて自動調整されます。手動範囲は 400x400 から 3840x2560 です",
            "distance_hint": "  距離は単眼推定です: 距離 = 顔幅補正cm × 焦点距離補正px / 顔枠幅px",
            "section_face_focus": "顔フォーカス",
            "no_focused_faces": "現在の画面で登録済みの顔は認識されていません",
            "section_register": "新しい顔を登録",
            "register_hint": "  先に写真を撮ってプレビューし、中国語名と英字IDを入力して保存します",
            "take_photo": "📷  撮影",
            "section_status": "実行状態",
            "face_db_size": "顔DBサイズ",
            "distance": "距離",
            "gaze_short": "視線回数",
            "waiting_connection": "接続待機中…",
            "exit_program": "プログラムを終了",
            "running": "実行中",
            "no_behavior_stats": "居眠り / 雑談の統計はありません",
            "export_stats_title": "行動統計を書き出し",
            "export_heading": "faceX 行動統計",
            "export_rule_stats": "統計ルール: 居眠り=連続閉眼が{eye_seconds:.0f}秒超過。雑談=20秒以上の連続した口の開閉で、切替間隔は3秒以内",
            "export_rule_warning": "警告ルール: 居眠り警告={sleep_seconds:.0f}秒。雑談警告={chat_seconds:.0f}秒",
            "export_failed": "書き出し失敗",
            "status_stats_reset": "行動統計をリセットしました",
            "status_stats_exported": "行動統計を書き出しました: {path}",
            "status_window_size": "ウィンドウサイズ: {width}x{height}",
            "status_capture_size": "処理サイズを {width}x{height} に自動調整しました",
            "status_landmarks_on": "ランドマーク表示: オン",
            "status_landmarks_off": "ランドマーク表示: オフ",
            "status_device": "{label}: {value}",
            "status_switch_camera": "カメラ {index} に切り替え中",
            "status_window_refreshed": "ウィンドウ一覧を更新しました: {count} 件",
            "status_no_windows": "取得可能なウィンドウが見つかりません",
            "status_source": "キャプチャ元: {title}",
            "status_focus_all": "全画面に戻しました",
            "status_focus": "フォーカス: {face_id}",
            "status_exiting": "終了しています...",
            "warn_title": "確認",
            "warn_camera_index": "有効なカメラ番号を入力してください",
            "warn_select_window": "先にウィンドウを選択してください",
            "voice_no_api_key": "先に API Key を入力してください",
            "voice_fetching": "取得中...",
            "voice_fetch_failed": "取得失敗: {error}",
            "voice_fetched": "{models} 個のモデル / {voices} 個の声を取得しました",
            "voice_test_playing": "テスト再生: {name}",
            "voice_test_failed": "テスト再生に失敗しました",
            "behavior_sleeping": "居眠り中",
            "behavior_chatting": "雑談中",
            "behavior_line": "{name}: 居眠り {sleep_count}回/{sleep_total}、雑談 {chat_count}回/{chat_total}、警告 {warning_count}回、統計進捗 居{sleep_count_progress:.0f}/{sleep_count_limit:.0f}s 雑{chat_count_progress:.0f}/{chat_count_limit:.0f}s、警告進捗 居{sleep_warning_progress:.0f}/{sleep_limit:.0f}s 雑{chat_warning_progress:.0f}/{chat_limit:.0f}s{suffix}",
            "register_capturing": "⏳ 次のフレームを取得中…",
            "register_timeout": "⚠ タイムアウトしました。カメラが正常に動作しているか確認してください",
            "register_ready": "撮影済みです。保存情報を確認してください",
            "register_dialog_title": "新しい顔を登録",
            "register_question": "この人は誰ですか？",
            "register_id": "英字ID（ファイル名）",
            "register_name": "中国語名",
            "register_confirm": "登録を確定",
            "cancel": "キャンセル",
            "warn_enter_id": "英字IDを入力してください",
            "warn_enter_name": "中国語名を入力してください",
            "warn_invalid_id": "英字IDに使えるのは英字、数字、アンダースコア、ハイフンのみです",
            "error_title": "エラー",
            "error_save_file": "ファイル保存に失敗しました: {error}",
            "register_done": "✓ {name}（{id}）を登録しました",
            "warning_behavior_chat": "雑談",
            "fallback_warning_prefix": "{name}{behavior}、警告{count}回。",
        },
    }

    def __init__(self, config: AppConfig):
        self.config = config
        self._reg_callback = None
        self._reg_dialog_open = False
        self._window_choices = []
        self._closing = False
        self._face_tiles = {}
        self._face_photos = {}
        self._faces_signature = None
        self._behavior_stats_signature = None
        self._panel_collapsed = False
        self._video_photo = None
        self._warning_test_player = ElevenLabsWarningPlayer()
        self._localized_widgets = []
        self._language_refreshers = []
        self.root = tk.Tk()
        self.language_var = tk.StringVar(value=self.LANGUAGES.get(self.config.language, "中文"))
        self.sv_eye_closed_count = tk.StringVar(value="0")
        self.sv_mouth_open_count = tk.StringVar(value="0")
        self.sv_gaze_direction_count = tk.StringVar(value="0")
        self.sv_audio_level = tk.StringVar(value="0.000")
        self.sv_distance = tk.StringVar(value="--")
        self.sv_behavior_stats = tk.StringVar(value=self._t("no_behavior_stats"))
        self._build_window()
        self._build_ui()
        self._start_status_poll()
        self._start_pending_face_poll()

    # ══════════════════════════════════════
    #  窗口基础
    # ══════════════════════════════════════

    def _t(self, key, **kwargs):
        lang = self.config.language if self.config.language in self.I18N else "zh"
        text = self.I18N.get(lang, {}).get(key, self.I18N["zh"].get(key, key))
        if kwargs:
            try:
                return text.format(**kwargs)
            except (KeyError, ValueError):
                return text
        return text

    def _add_i18n(self, widget, key, option="text", prefix="", suffix="", **kwargs):
        self._localized_widgets.append((widget, option, key, prefix, suffix, kwargs))
        self._apply_i18n_widget(widget, option, key, prefix, suffix, kwargs)
        return widget

    def _apply_i18n_widget(self, widget, option, key, prefix, suffix, kwargs):
        try:
            widget.configure(**{option: f"{prefix}{self._t(key, **kwargs)}{suffix}"})
        except tk.TclError:
            pass

    def _refresh_language(self):
        self.root.title(self._t("window_title"))
        self.language_var.set(self.LANGUAGES.get(self.config.language, "中文"))
        if hasattr(self, "panel_toggle_btn"):
            self.panel_toggle_btn.configure(
                text=self._t("expand_panel" if self._panel_collapsed else "collapse_panel")
            )
        for widget, option, key, prefix, suffix, kwargs in self._localized_widgets:
            if widget is getattr(self, "video_label", None) and getattr(self, "_video_photo", None) is not None:
                continue
            self._apply_i18n_widget(widget, option, key, prefix, suffix, kwargs)
        for callback in self._language_refreshers:
            callback()
        self._render_behavior_stats()
        self._render_face_focus_list(force=True)

    def _build_window(self):
        self.root.title(self._t("window_title"))
        icon_path = "faceX.ico"
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except tk.TclError:
                pass
        try:
            dpi = self.root.winfo_fpixels("1i")
            self.root.tk.call("tk", "scaling", dpi / 72.0)
        except Exception:
            pass
        self.root.geometry(f"{self.config.window_width}x{self.config.window_height}")
        self.root.minsize(400, 400)
        self.root.maxsize(3840, 2560)
        self.root.resizable(True, True)
        self.root.configure(bg=self.BG)
        # 始终置顶，方便调节
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self._request_exit)
        self.root.bind("<Escape>", lambda _e: self._request_exit())
        self.root.bind("q", lambda _e: self._request_exit())
        self.root.bind("s", self._handle_register_key)
        self.root.bind("l", self._handle_landmarks_key)
        self._apply_window_mode()

    # ══════════════════════════════════════
    #  UI 布局
    # ══════════════════════════════════════

    def _build_ui(self):
        root = self.root

        # ── 顶部标题栏 ──
        header = tk.Frame(root, bg=self.ACCENT, height=4)
        header.pack(fill="x")

        title_frame = tk.Frame(root, bg=self.BG, pady=14)
        title_frame.pack(fill="x", padx=18)

        tk.Label(
            title_frame, text="⬡  faceX",
            font=(self.UI_FONT, 18, "bold"),
            fg=self.ACCENT, bg=self.BG
        ).pack(side="left")

        tk.Label(
            title_frame, text="v5.2",
            font=(self.UI_FONT, 9),
            fg=self.TEXT_DIM, bg=self.BG
        ).pack(side="left", padx=(6, 0), pady=(6, 0))

        language_row = tk.Frame(title_frame, bg=self.BG)
        language_row.pack(side="left", padx=(18, 0))
        language_label = tk.Label(
            language_row,
            text=self._t("section_language"),
            font=(self.UI_FONT, 9),
            fg=self.TEXT_DIM,
            bg=self.BG,
        )
        self._add_i18n(language_label, "section_language")
        language_label.pack(side="left", padx=(0, 6))
        self.language_combo = ttk.Combobox(
            language_row,
            textvariable=self.language_var,
            values=list(self.LANGUAGES.values()),
            state="readonly",
            width=8,
        )
        self.language_combo.pack(side="left")

        def apply_language(_event=None):
            reverse = {label: code for code, label in self.LANGUAGES.items()}
            self.config.language = reverse.get(self.language_var.get(), "zh")
            self._refresh_language()

        self.language_combo.bind("<<ComboboxSelected>>", apply_language)

        # 状态指示灯
        self.status_dot = tk.Label(
            title_frame, text="●",
            font=(self.UI_FONT, 14),
            fg=self.SUCCESS, bg=self.BG
        )
        self.status_dot.pack(side="right")

        self.panel_toggle_btn = tk.Button(
            title_frame,
            text=self._t("collapse_panel"),
            font=(self.UI_FONT, 9),
            fg=self.TEXT,
            bg=self.BORDER,
            activeforeground=self.TEXT,
            activebackground="#3a405c",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=3,
            command=self._toggle_control_panel,
        )
        self.panel_toggle_btn.pack(side="right", padx=(0, 10))

        self._divider(root)

        self.main_frame = tk.Frame(root, bg=self.BG)
        self.main_frame.pack(fill="both", expand=True)

        self.video_frame = tk.Frame(self.main_frame, bg="#05070b")
        self.video_frame.pack(side="left", fill="both", expand=True)
        self.video_frame.pack_propagate(False)
        self.video_frame.bind("<Configure>", self._on_video_area_resize)

        self.video_label = tk.Label(
            self.video_frame,
            text=self._t("waiting_video"),
            font=(self.UI_FONT, 14),
            fg=self.TEXT_DIM,
            bg="#05070b",
            anchor="center",
        )
        self._add_i18n(self.video_label, "waiting_video")
        self.video_label.pack(fill="both", expand=True)

        self.panel_container = tk.Frame(self.main_frame, bg=self.BG, width=self.config.panel_width)
        self.panel_container.pack(side="right", fill="y")
        self.panel_container.pack_propagate(False)

        self.panel_grip = tk.Frame(self.main_frame, bg=self.BORDER, width=6, cursor="sb_h_double_arrow")
        self.panel_grip.pack(side="right", fill="y")
        self.panel_grip.bind("<ButtonPress-1>", self._start_panel_resize)
        self.panel_grip.bind("<B1-Motion>", self._resize_panel)
        self.panel_grip.bind("<ButtonRelease-1>", self._finish_panel_resize)

        # ── 滚动内容区 ──
        canvas = tk.Canvas(self.panel_container, bg=self.BG, highlightthickness=0)
        self.scroll_frame = tk.Frame(canvas, bg=self.BG)
        self._wrap_labels = []

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        scroll_window = canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")

        def resize_scroll_frame(event):
            canvas.itemconfigure(scroll_window, width=event.width)
            self._update_wrap_lengths(event.width)

        canvas.bind("<Configure>", resize_scroll_frame)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(self.panel_container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        # 鼠标滚轮支持
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        f = self.scroll_frame

        # ── 各功能区块 ──
        self._section_language(f)
        self._section_source(f)
        self._section_detection(f)
        self._section_recognition(f)
        self._section_behavior(f)
        self._section_performance(f)
        self._section_display(f)
        self._section_capture(f)
        self._section_face_focus(f)
        self._section_register(f)
        self._section_status(f)
        self._start_video_poll()

    # ══════════════════════════════════════
    #  辅助控件
    # ══════════════════════════════════════

    def _divider(self, parent, padx=0):
        tk.Frame(parent, bg=self.BORDER, height=1).pack(
            fill="x", padx=padx, pady=4
        )

    def _section_header(self, parent, icon, title, color=None):
        f = tk.Frame(parent, bg=self.BG, pady=2)
        f.pack(fill="x", padx=18, pady=(10, 4))
        clr = color or self.ACCENT
        if title in self.I18N["zh"]:
            text = f"{icon}  {self._t(title)}"
            label = tk.Label(f, text=text, font=self.FONT_TITLE, fg=clr, bg=self.BG)
            self._add_i18n(label, title, prefix=f"{icon}  ")
        else:
            label = tk.Label(f, text=f"{icon}  {title}", font=self.FONT_TITLE, fg=clr, bg=self.BG)
        label.pack(side="left")

    def _hint_label(self, parent, text, bg=None):
        label = tk.Label(
            parent,
            text=self._t(text) if text in self.I18N["zh"] else text,
            font=self.FONT_SMALL, fg=self.TEXT_DIM, bg=bg or self.BG,
            anchor="w", wraplength=320, justify="left"
        )
        if text in self.I18N["zh"]:
            self._add_i18n(label, text)
        self._wrap_labels.append(label)
        return label

    def _toggle_control_panel(self):
        if self._panel_collapsed:
            self.panel_container.pack(side="right", fill="y")
            self.panel_grip.pack(side="right", fill="y")
            self.panel_container.configure(width=self.config.panel_width)
            self.panel_toggle_btn.configure(text=self._t("collapse_panel"))
            self._panel_collapsed = False
        else:
            self.panel_container.pack_forget()
            self.panel_grip.pack_forget()
            self.panel_toggle_btn.configure(text=self._t("expand_panel"))
            self._panel_collapsed = True

    def _start_panel_resize(self, event):
        self._panel_resize_start_x = event.x_root
        self._panel_resize_start_width = self.panel_container.winfo_width()

    def _resize_panel(self, event):
        start_x = getattr(self, "_panel_resize_start_x", event.x_root)
        start_width = getattr(
            self,
            "_panel_resize_start_width",
            self.panel_container.winfo_width(),
        )
        width = max(360, min(1000, start_width - (event.x_root - start_x)))
        self.panel_container.configure(width=width)
        self._update_wrap_lengths(width)

    def _finish_panel_resize(self, _event):
        width = self.panel_container.winfo_width()
        self.config.panel_width = width
        self._update_wrap_lengths(width)

    def _update_wrap_lengths(self, width=None):
        width = width or self.panel_container.winfo_width()
        wrap = max(260, int(width) - 90)
        for label in self._wrap_labels:
            try:
                label.configure(wraplength=wrap)
            except tk.TclError:
                pass
        if hasattr(self, "behavior_stats_label"):
            try:
                self.behavior_stats_label.configure(wraplength=wrap)
            except tk.TclError:
                pass

    def _apply_window_mode(self):
        fullscreen = self.config.window_mode == "borderless_fullscreen"
        self.root.attributes("-fullscreen", fullscreen)

    def _set_window_size(self, width, height):
        self.config.window_mode = "windowed"
        if hasattr(self, "window_mode_var"):
            self.window_mode_var.set("windowed")
        self.root.attributes("-fullscreen", False)
        width = max(400, min(3840, int(width)))
        height = max(400, min(2560, int(height)))
        self.root.geometry(f"{width}x{height}")
        self.config.window_width = max(1080, width)
        self.config.window_height = max(720, height)
        self.config.status_message = self._t("status_window_size", width=width, height=height)

    def _on_video_area_resize(self, event):
        if event.width < 1 or event.height < 1:
            return
        width = max(400, min(3840, int(event.width)))
        height = max(400, min(2560, int(event.height)))
        if width == self.config.capture_width and height == self.config.capture_height:
            return

        if hasattr(self, "_resize_after_id"):
            self.root.after_cancel(self._resize_after_id)

        def commit():
            self.config.capture_width = width
            self.config.capture_height = height
            self.config.status_message = self._t("status_capture_size", width=width, height=height)

        self._resize_after_id = self.root.after(250, commit)

    def _toggle_landmarks(self):
        self.config.show_landmarks = not self.config.show_landmarks
        self.config.status_message = (
            self._t("status_landmarks_on") if self.config.show_landmarks else self._t("status_landmarks_off")
        )

    def _key_from_text_input(self, event):
        widget_class = event.widget.winfo_class()
        return widget_class in {"Entry", "TEntry", "Text", "Spinbox", "TSpinbox"}

    def _handle_register_key(self, event):
        if not self._key_from_text_input(event):
            self._on_register()

    def _handle_landmarks_key(self, event):
        if not self._key_from_text_input(event):
            self._toggle_landmarks()

    def _start_video_poll(self):
        def poll():
            if self._closing:
                return
            frame = self.config.video_frame
            if frame is not None:
                try:
                    image = Image.fromarray(frame)
                    box_w = max(1, self.video_label.winfo_width())
                    box_h = max(1, self.video_label.winfo_height())
                    image.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
                    self._video_photo = ImageTk.PhotoImage(image)
                    self.video_label.configure(image=self._video_photo, text="")
                except tk.TclError:
                    return
            self.root.after(30, poll)

        self.root.after(30, poll)

    def _stat_cell(self, parent, label, var, column):
        cell = tk.Frame(parent, bg=self.PANEL)
        cell.grid(row=0, column=column, sticky="ew", padx=(0, 8) if column == 0 else (8, 0))
        label_widget = tk.Label(
            cell, text=self._t(label), font=self.FONT_SMALL,
            fg=self.TEXT_DIM, bg=self.PANEL, anchor="w"
        )
        self._add_i18n(label_widget, label)
        label_widget.pack(fill="x")
        tk.Label(
            cell, textvariable=var, font=(self.UI_FONT, 16, "bold"),
            fg=self.ACCENT, bg=self.PANEL, anchor="w"
        ).pack(fill="x")

    def _audio_meter_row(self, parent):
        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        row.pack(fill="x", padx=18, pady=2)
        row.columnconfigure(1, weight=1)

        label_widget = tk.Label(row, text=self._t("audio_level"), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
                 )
        self._add_i18n(label_widget, "audio_level")
        label_widget.grid(row=0, column=0, sticky="w")

        self.audio_meter = tk.Canvas(
            row, height=14, bg=self.BORDER,
            highlightthickness=0
        )
        self.audio_meter.grid(row=0, column=1, sticky="ew", padx=(4, 8))
        self.audio_meter_bar = self.audio_meter.create_rectangle(
            0, 0, 0, 14, fill=self.ACCENT, outline=""
        )

        tk.Label(row, textvariable=self.sv_audio_level,
                 font=self.FONT_MONO, fg=self.ACCENT, bg=self.PANEL,
                 width=6, anchor="e").grid(row=0, column=2, sticky="e")

    def _audio_device_row(self, parent, label, config_attr, kind):
        backend_status = audio_backend_status()
        devices = list_audio_devices(kind)
        if backend_status:
            values = [backend_status]
        elif not devices:
            values = [self._t("no_device")]
        else:
            values = [self._t("default_device")] + [
                f"{device['index']}: {device['name']}" for device in devices
            ]
        index_by_value = {self._t("default_device"): -1}
        for device in devices:
            index_by_value[f"{device['index']}: {device['name']}"] = device["index"]

        current_index = getattr(self.config, config_attr)
        current_value = self._t("default_device")
        if not devices:
            current_value = values[0]
        for value, index in index_by_value.items():
            if index == current_index:
                current_value = value
                break

        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=6)
        row.pack(fill="x", padx=18, pady=2)
        row.columnconfigure(1, weight=1)
        label_widget = tk.Label(
            row, text=self._t(label), font=self.FONT_LABEL,
            fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
        )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=0, column=0, sticky="w")

        var = tk.StringVar(value=current_value)
        state = "readonly" if devices else "disabled"
        combo = ttk.Combobox(row, textvariable=var, values=values, state=state)
        combo.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        def refresh_device_language():
            if backend_status:
                return
            selected_index = getattr(self.config, config_attr)
            if not devices:
                translated_values = [self._t("no_device")]
                var.set(translated_values[0])
            else:
                translated_values = [self._t("default_device")] + [
                    f"{device['index']}: {device['name']}" for device in devices
                ]
                if selected_index == -1:
                    var.set(self._t("default_device"))
            combo.configure(values=translated_values)

        self._language_refreshers.append(refresh_device_language)

        def apply_device(_event=None):
            if not devices:
                return
            value = var.get()
            if value == self._t("default_device"):
                index = -1
            else:
                index = index_by_value.get(value, -1)
            setattr(self.config, config_attr, index)
            self.config.status_message = self._t("status_device", label=self._t(label), value=var.get())

        combo.bind("<<ComboboxSelected>>", apply_device)

    def _update_audio_meter(self):
        if not hasattr(self, "audio_meter"):
            return
        level = float(self.config.audio_level)
        threshold = max(0.001, float(self.config.audio_threshold))
        width = max(1, self.audio_meter.winfo_width())
        ratio = min(1.0, level / max(threshold * 2.0, 0.001))
        color = self.SUCCESS if level >= threshold else self.ACCENT
        self.audio_meter.coords(self.audio_meter_bar, 0, 0, int(width * ratio), 14)
        self.audio_meter.itemconfigure(self.audio_meter_bar, fill=color)
        self.sv_audio_level.set(f"{level:.3f}")

    def _format_seconds(self, seconds):
        seconds = int(max(0, round(float(seconds))))
        minutes, sec = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours}h{minutes:02d}m{sec:02d}s"
        if minutes:
            return f"{minutes}m{sec:02d}s"
        return f"{sec}s"

    def _render_behavior_stats(self):
        stats = self.config.per_user_behavior_stats
        if not stats:
            self.sv_behavior_stats.set(self._t("no_behavior_stats"))
            return

        self.sv_behavior_stats.set("\n".join(self._behavior_stats_lines(stats)[:8]))

    def _behavior_stats_lines(self, stats=None):
        stats = self.config.per_user_behavior_stats if stats is None else stats
        lines = []
        sleep_limit = max(1.0, float(self.config.sleep_warning_seconds))
        chat_limit = max(1.0, float(self.config.chat_warning_seconds))
        sleep_count_limit = max(0.1, float(self.config.eye_count_seconds))
        chat_count_limit = 20.0
        for face_id, item in sorted(stats.items(), key=lambda pair: pair[1].get("name", pair[0])):
            name = item.get("name") or face_id
            sleep_total = float(item.get("sleep_seconds", 0.0)) + float(item.get("sleep_current_seconds", 0.0))
            chat_total = float(item.get("chat_seconds", 0.0)) + float(item.get("chat_current_seconds", 0.0))
            warning_count = int(item.get("warning_count", 0))
            sleep_count_progress = min(sleep_count_limit, float(item.get("sleep_progress_seconds", 0.0)))
            chat_count_progress = min(chat_count_limit, float(item.get("chat_progress_seconds", 0.0)))
            sleep_warning_progress = min(sleep_limit, float(item.get("sleep_warning_progress_seconds", 0.0)))
            chat_warning_progress = min(chat_limit, float(item.get("chat_warning_progress_seconds", 0.0)))
            state = []
            if item.get("sleeping"):
                state.append(self._t("behavior_sleeping"))
            if item.get("chatting"):
                state.append(self._t("behavior_chatting"))
            suffix = f"  {' / '.join(state)}" if state else ""
            lines.append(
                self._t(
                    "behavior_line",
                    name=name,
                    sleep_count=int(item.get("sleep_count", 0)),
                    sleep_total=self._format_seconds(sleep_total),
                    chat_count=int(item.get("chat_count", 0)),
                    chat_total=self._format_seconds(chat_total),
                    warning_count=warning_count,
                    sleep_count_progress=sleep_count_progress,
                    sleep_count_limit=sleep_count_limit,
                    chat_count_progress=chat_count_progress,
                    chat_count_limit=chat_count_limit,
                    sleep_warning_progress=sleep_warning_progress,
                    sleep_limit=sleep_limit,
                    chat_warning_progress=chat_warning_progress,
                    chat_limit=chat_limit,
                    suffix=suffix,
                )
            )
        return lines

    def _reset_behavior_stats(self):
        self.config.behavior_reset_token += 1
        self.config.per_user_behavior_stats = {}
        self.sv_behavior_stats.set(self._t("no_behavior_stats"))
        self.config.status_message = self._t("status_stats_reset")

    def _export_behavior_stats(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=self._t("export_stats_title"),
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            initialfile="faceX_behavior_stats.txt",
        )
        if not path:
            return

        lines = [
            self._t("export_heading"),
            "",
            self._t("export_rule_stats", eye_seconds=self.config.eye_count_seconds),
            self._t(
                "export_rule_warning",
                sleep_seconds=self.config.sleep_warning_seconds,
                chat_seconds=self.config.chat_warning_seconds,
            ),
            "",
        ]
        stats_lines = self._behavior_stats_lines()
        lines.extend(stats_lines if stats_lines else [self._t("no_behavior_stats")])
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
        except OSError as exc:
            messagebox.showerror(self._t("export_failed"), str(exc), parent=self.root)
            return
        self.config.status_message = self._t("status_stats_exported", path=path)

    def _slider_row(self, parent, label, var_name, from_, to, resolution,
                    fmt="{:.2f}", config_attr=None):
        """带标签+数值显示的滑块行"""
        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=6)
        row.pack(fill="x", padx=18, pady=2)
        row.columnconfigure(1, weight=1)

        label_widget = tk.Label(row, text=self._t(label), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
                 )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=0, column=0, sticky="w")

        val_var = tk.DoubleVar(value=getattr(self.config, config_attr or var_name))

        val_label = tk.Label(
            row, textvariable=val_var,  # 先绑后格式化
            font=self.FONT_MONO, fg=self.ACCENT, bg=self.PANEL, width=6, anchor="e"
        )
        val_label.grid(row=0, column=2, sticky="e")

        # 用 StringVar 显示格式化值
        disp_var = tk.StringVar(value=fmt.format(val_var.get()))
        val_label.configure(textvariable=disp_var)

        def on_slide(val):
            v = float(val)
            disp_var.set(fmt.format(v))
            if config_attr:
                setattr(self.config, config_attr, v)

        slider = tk.Scale(
            row, from_=from_, to=to, resolution=resolution,
            orient="horizontal", variable=val_var,
            command=on_slide,
            bg=self.PANEL, fg=self.TEXT, troughcolor=self.BORDER,
            activebackground=self.ACCENT, highlightthickness=0,
            sliderrelief="flat", showvalue=False
        )
        slider.grid(row=0, column=1, sticky="ew", padx=(4, 8))

        return val_var

    def _int_slider_row(self, parent, label, from_, to, config_attr):
        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=6)
        row.pack(fill="x", padx=18, pady=2)
        row.columnconfigure(1, weight=1)

        label_widget = tk.Label(row, text=self._t(label), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
                 )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=0, column=0, sticky="w")

        val_var = tk.IntVar(value=getattr(self.config, config_attr))
        disp_var = tk.StringVar(value=str(val_var.get()))

        tk.Label(row, textvariable=disp_var,
                 font=self.FONT_MONO, fg=self.ACCENT, bg=self.PANEL,
                 width=6, anchor="e").grid(row=0, column=2, sticky="e")

        def on_slide(val):
            v = int(float(val))
            disp_var.set(str(v))
            setattr(self.config, config_attr, v)

        tk.Scale(
            row, from_=from_, to=to, resolution=1,
            orient="horizontal", variable=val_var,
            command=on_slide,
            bg=self.PANEL, fg=self.TEXT, troughcolor=self.BORDER,
            activebackground=self.ACCENT2, highlightthickness=0,
            sliderrelief="flat", showvalue=False
        ).grid(row=0, column=1, sticky="ew", padx=(4, 8))

    def _precise_slider_row(self, parent, label, from_, to, resolution,
                            config_attr, fmt="{:.2f}"):
        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=6)
        row.pack(fill="x", padx=18, pady=2)
        row.columnconfigure(1, weight=1)

        label_widget = tk.Label(row, text=self._t(label), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
                 )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=0, column=0, sticky="w")

        val_var = tk.DoubleVar(value=getattr(self.config, config_attr))
        disp_var = tk.StringVar(value=fmt.format(val_var.get()))

        def commit_value(value=None):
            try:
                v = float(disp_var.get() if value is None else value)
            except ValueError:
                v = val_var.get()
            v = max(from_, min(to, v))
            val_var.set(v)
            disp_var.set(fmt.format(v))
            setattr(self.config, config_attr, v)

        def on_slide(val):
            commit_value(val)

        tk.Scale(
            row, from_=from_, to=to, resolution=resolution,
            orient="horizontal", variable=val_var,
            command=on_slide,
            bg=self.PANEL, fg=self.TEXT, troughcolor=self.BORDER,
            activebackground=self.ACCENT, highlightthickness=0,
            sliderrelief="flat", showvalue=False,
            length=220
        ).grid(row=0, column=1, sticky="ew", padx=(4, 8))

        entry = tk.Entry(
            row, textvariable=disp_var, font=self.FONT_MONO,
            fg=self.ACCENT, bg=self.BORDER, insertbackground=self.ACCENT,
            relief="flat", width=6, justify="right"
        )
        entry.grid(row=0, column=2, sticky="e")
        entry.bind("<Return>", lambda _e: commit_value())
        entry.bind("<FocusOut>", lambda _e: commit_value())

    def _entry_row(self, parent, row_index, label, config_attr, show=None):
        label_widget = tk.Label(
            parent,
            text=self._t(label),
            font=self.FONT_LABEL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            width=10,
            anchor="w",
        )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=row_index, column=0, sticky="w", pady=2)
        var = tk.StringVar(value=getattr(self.config, config_attr))
        entry = tk.Entry(
            parent,
            textvariable=var,
            font=self.FONT_MONO,
            fg=self.TEXT,
            bg=self.BORDER,
            insertbackground=self.ACCENT,
            relief="flat",
            show=show,
        )
        entry.grid(row=row_index, column=1, sticky="ew", padx=(8, 0), pady=2)

        def commit(_event=None):
            setattr(self.config, config_attr, var.get())

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        return entry, var

    def _warning_prefix_tokens_row(self, parent, row_index):
        row = tk.Frame(parent, bg=self.PANEL)
        row.grid(row=row_index, column=1, sticky="ew", padx=(8, 0), pady=(0, 4))
        label_widget = tk.Label(
            row,
            text=self._t("tokens_label"),
            font=self.FONT_SMALL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
        )
        self._add_i18n(label_widget, "tokens_label")
        label_widget.pack(side="left")
        for token, desc in (
            ("{name}", "token_name"),
            ("{behavior}", "token_behavior"),
            ("{count}", "token_count"),
        ):
            tk.Button(
                row,
                text=token,
                font=self.FONT_SMALL,
                fg=self.ACCENT,
                bg=self.BORDER,
                activeforeground=self.BG,
                activebackground=self.ACCENT,
                relief="flat",
                cursor="hand2",
                padx=6,
                pady=1,
                command=lambda value=token: self._insert_warning_prefix_token(value),
            ).pack(side="left", padx=(2, 4))
            desc_label = tk.Label(
                row,
                text=self._t(desc),
                font=self.FONT_SMALL,
                fg=self.TEXT_DIM,
                bg=self.PANEL,
            )
            self._add_i18n(desc_label, desc)
            desc_label.pack(side="left", padx=(0, 6))

    def _insert_warning_prefix_token(self, token):
        entry = getattr(self, "warning_prefix_entry", None)
        var = getattr(self, "warning_prefix_var", None)
        if entry is None or var is None:
            return
        try:
            index = entry.index(tk.INSERT)
        except tk.TclError:
            index = len(var.get())
        value = var.get()
        var.set(value[:index] + token + value[index:])
        self.config.warning_prefix_template = var.get()
        try:
            entry.icursor(index + len(token))
            entry.focus_set()
        except tk.TclError:
            pass

    def _embedded_precise_slider_row(
        self,
        parent,
        row_index,
        label,
        from_,
        to,
        resolution,
        config_attr,
        fmt="{:.2f}",
    ):
        label_widget = tk.Label(
            parent,
            text=self._t(label),
            font=self.FONT_LABEL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            width=10,
            anchor="w",
        )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=row_index, column=0, sticky="w", pady=2)
        holder = tk.Frame(parent, bg=self.PANEL)
        holder.grid(row=row_index, column=1, sticky="ew", padx=(8, 0), pady=2)
        holder.columnconfigure(0, weight=1)

        val_var = tk.DoubleVar(value=getattr(self.config, config_attr))
        disp_var = tk.StringVar(value=fmt.format(val_var.get()))

        def commit_value(value=None):
            try:
                v = float(disp_var.get() if value is None else value)
            except ValueError:
                v = val_var.get()
            v = max(from_, min(to, v))
            val_var.set(v)
            disp_var.set(fmt.format(v))
            setattr(self.config, config_attr, v)

        tk.Scale(
            holder,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            variable=val_var,
            command=commit_value,
            bg=self.PANEL,
            fg=self.TEXT,
            troughcolor=self.BORDER,
            activebackground=self.ACCENT,
            highlightthickness=0,
            sliderrelief="flat",
            showvalue=False,
            length=180,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        entry = tk.Entry(
            holder,
            textvariable=disp_var,
            font=self.FONT_MONO,
            fg=self.ACCENT,
            bg=self.BORDER,
            insertbackground=self.ACCENT,
            relief="flat",
            width=6,
            justify="right",
        )
        entry.grid(row=0, column=1, sticky="e")
        entry.bind("<Return>", lambda _e: commit_value())
        entry.bind("<FocusOut>", lambda _e: commit_value())

    def _elevenlabs_combo_row(self, parent, row_index, label, var, config_attr, combo_attr):
        label_widget = tk.Label(
            parent,
            text=self._t(label),
            font=self.FONT_LABEL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            width=10,
            anchor="w",
        )
        self._add_i18n(label_widget, label)
        label_widget.grid(row=row_index, column=0, sticky="w", pady=2)
        combo = ttk.Combobox(
            parent,
            textvariable=var,
            values=[var.get()] if var.get() else [],
            state="readonly",
            font=self.FONT_LABEL,
        )
        combo.grid(row=row_index, column=1, sticky="ew", padx=(8, 0), pady=2)

        def commit(_event=None):
            selected = var.get()
            choices = (
                self.elevenlabs_model_choices
                if config_attr == "elevenlabs_model_id"
                else self.elevenlabs_voice_choices
            )
            setattr(self.config, config_attr, choices.get(selected, selected))

        combo.bind("<<ComboboxSelected>>", commit)
        setattr(self, combo_attr, combo)

    def _refresh_elevenlabs_options(self):
        api_key = self.config.elevenlabs_api_key
        if not api_key:
            self.elevenlabs_status_var.set(self._t("voice_no_api_key"))
            return
        self.elevenlabs_status_var.set(self._t("voice_fetching"))

        def worker():
            try:
                models = fetch_elevenlabs_models(api_key)
                voices = fetch_elevenlabs_voices(api_key)
            except Exception as exc:
                self.root.after(0, lambda: self.elevenlabs_status_var.set(self._t("voice_fetch_failed", error=exc)))
                return
            self.root.after(0, lambda: self._apply_elevenlabs_options(models, voices))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_elevenlabs_options(self, models, voices):
        self.elevenlabs_model_choices = {
            f"{item['name']} ({item['id']})": item["id"]
            for item in models
        }
        self.elevenlabs_voice_choices = {
            f"{item['name']} ({item['id']})": item["id"]
            for item in voices
        }

        model_values = list(self.elevenlabs_model_choices.keys())
        voice_values = list(self.elevenlabs_voice_choices.keys())
        self.elevenlabs_model_combo.configure(values=model_values)
        self.elevenlabs_voice_combo.configure(values=voice_values)

        self._select_elevenlabs_combo_value(
            self.elevenlabs_model_var,
            self.elevenlabs_model_choices,
            self.config.elevenlabs_model_id,
        )
        self._select_elevenlabs_combo_value(
            self.elevenlabs_voice_var,
            self.elevenlabs_voice_choices,
            self.config.elevenlabs_voice_id,
        )
        self.elevenlabs_status_var.set(self._t("voice_fetched", models=len(models), voices=len(voices)))

    def _select_elevenlabs_combo_value(self, var, choices, current_id):
        for label, item_id in choices.items():
            if item_id == current_id:
                var.set(label)
                return
        if choices:
            label, item_id = next(iter(choices.items()))
            var.set(label)
            if var is self.elevenlabs_model_var:
                self.config.elevenlabs_model_id = item_id
            else:
                self.config.elevenlabs_voice_id = item_id
        else:
            var.set(current_id)

    def _render_warning_word_rows(self):
        if not hasattr(self, "warning_words_frame"):
            return
        for child in self.warning_words_frame.winfo_children():
            child.destroy()

        face_names = self._load_face_name_map()
        if not face_names:
            tk.Label(
                self.warning_words_frame,
                text=self._t("no_registered_users"),
                font=self.FONT_SMALL,
                fg=self.TEXT_DIM,
                bg=self.PANEL,
                anchor="w",
            ).grid(row=0, column=0, columnspan=2, sticky="ew")
            return

        words = dict(self.config.user_warning_words)
        for row, (face_id, name) in enumerate(sorted(face_names.items(), key=lambda item: item[1])):
            self.warning_words_frame.columnconfigure(1, weight=1)
            tk.Label(
                self.warning_words_frame,
                text=name,
                font=self.FONT_LABEL,
                fg=self.TEXT,
                bg=self.PANEL,
                width=10,
                anchor="w",
            ).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=words.get(face_id, self._t("default_warning_words")))
            entry = tk.Entry(
                self.warning_words_frame,
                textvariable=var,
                font=self.FONT_LABEL,
                fg=self.TEXT,
                bg=self.BORDER,
                insertbackground=self.ACCENT,
                relief="flat",
            )
            entry.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)

            def commit(_event=None, key=face_id, text_var=var):
                updated = dict(self.config.user_warning_words)
                updated[key] = text_var.get().strip()
                self.config.user_warning_words = updated

            entry.bind("<Return>", commit)
            entry.bind("<FocusOut>", commit)
            tk.Button(
                self.warning_words_frame,
                text=self._t("test_playback"),
                font=self.FONT_SMALL,
                fg=self.BG,
                bg=self.ACCENT,
                activeforeground=self.BG,
                activebackground="#67e8cf",
                relief="flat",
                cursor="hand2",
                padx=8,
                pady=2,
                command=lambda key=face_id, user_name=name, text_var=var, save=commit: (
                    save(),
                    self._test_warning_playback(key, user_name, text_var.get()),
                ),
            ).grid(row=row, column=2, sticky="e", padx=(6, 0), pady=2)

    def _test_warning_playback(self, face_id, name, warning_words):
        if getattr(self, "warning_prefix_var", None) is not None:
            self.config.warning_prefix_template = self.warning_prefix_var.get()
        message = self._build_warning_message(name, self._t("warning_behavior_chat"), 1, warning_words)
        played, reason = self._warning_test_player.warn(
            self.config.elevenlabs_api_key,
            self.config.elevenlabs_voice_id,
            message,
            key=(face_id, "test_playback"),
            model_id=self.config.elevenlabs_model_id,
            speed=self.config.elevenlabs_speed,
            pitch=self.config.elevenlabs_pitch,
            cache_id=face_id,
            cooldown_seconds=1.0,
        )
        if played:
            self.elevenlabs_status_var.set(self._t("voice_test_playing", name=name))
            self.config.status_message = self._t("voice_test_playing", name=message)
        else:
            self.elevenlabs_status_var.set(reason or self._t("voice_test_failed"))

    def _build_warning_message(self, name, behavior, count, warning_words):
        prefix = self.config.warning_prefix_template
        try:
            prefix = prefix.format(name=name, behavior=behavior, count=count)
        except (KeyError, ValueError):
            prefix = self._t("fallback_warning_prefix", name=name, behavior=behavior, count=count)
        return f"{prefix}{(warning_words or self._t('default_warning_words')).strip()}"

    def _is_valid_en_id(self, value):
        return re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None

    def _request_exit(self):
        if self._closing:
            return
        self._remember_window_size()
        self._closing = True
        self.config.exit_requested = True
        self.config.status_message = self._t("status_exiting")
        self.root.quit()

    def _remember_window_size(self):
        if self.root.attributes("-fullscreen"):
            return
        try:
            self.root.update_idletasks()
            width = self.root.winfo_width()
            height = self.root.winfo_height()
        except tk.TclError:
            return
        self.config.window_width = max(1080, min(3840, int(width)))
        self.config.window_height = max(720, min(2560, int(height)))

    def _number_entry_row(self, parent, label, config_attr, minimum, maximum):
        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=6)
        row.pack(fill="x", padx=18, pady=2)

        label_widget = tk.Label(row, text=self._t(label), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
                 )
        self._add_i18n(label_widget, label)
        label_widget.pack(side="left")

        var = tk.IntVar(value=getattr(self.config, config_attr))

        def commit():
            try:
                value = int(var.get())
            except (tk.TclError, ValueError):
                value = getattr(self.config, config_attr)
            value = max(minimum, min(maximum, value))
            var.set(value)
            setattr(self.config, config_attr, value)

        spin = tk.Spinbox(
            row, from_=minimum, to=maximum, increment=16,
            textvariable=var, command=commit,
            font=self.FONT_MONO, bg=self.BORDER, fg=self.TEXT,
            insertbackground=self.ACCENT, relief="flat",
            width=8, justify="right"
        )
        spin.pack(side="right")
        spin.bind("<Return>", lambda _e: commit())
        spin.bind("<FocusOut>", lambda _e: commit())
        return var

    # ══════════════════════════════════════
    #  功能区：捕获源
    # ══════════════════════════════════════

    def _section_language(self, parent):
        self._section_header(parent, "◇", "section_language")
        card = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        card.pack(fill="x", padx=18, pady=2)
        card.columnconfigure(1, weight=1)
        label = tk.Label(
            card,
            text=self._t("language_label"),
            font=self.FONT_LABEL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            width=14,
            anchor="w",
        )
        self._add_i18n(label, "language_label")
        label.grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(
            card,
            textvariable=self.language_var,
            values=list(self.LANGUAGES.values()),
            state="readonly",
            width=10,
        )
        combo.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        def apply_language(_event=None):
            reverse = {label_text: code for code, label_text in self.LANGUAGES.items()}
            self.config.language = reverse.get(self.language_var.get(), "zh")
            self._refresh_language()

        combo.bind("<<ComboboxSelected>>", apply_language)
        self._hint_label(parent, "language_hint").pack(fill="x", padx=18, pady=(0, 4))

    def _section_source(self, parent):
        self._section_header(parent, "▤", "section_source")

        card = tk.Frame(parent, bg=self.PANEL, padx=12, pady=10)
        card.pack(fill="x", padx=18, pady=2)
        card.columnconfigure(1, weight=1)

        self.source_mode_var = tk.StringVar(value=self.config.source_mode)

        def apply_source_mode():
            self.config.source_mode = self.source_mode_var.get()

        camera_radio = tk.Radiobutton(
            card, text=self._t("source_camera"), value="camera",
            variable=self.source_mode_var, command=apply_source_mode,
            font=self.FONT_LABEL, fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL, selectcolor=self.BORDER
        )
        self._add_i18n(camera_radio, "source_camera")
        camera_radio.grid(row=0, column=0, sticky="w")

        window_radio = tk.Radiobutton(
            card, text=self._t("source_window"), value="window",
            variable=self.source_mode_var, command=apply_source_mode,
            font=self.FONT_LABEL, fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL, selectcolor=self.BORDER
        )
        self._add_i18n(window_radio, "source_window")
        window_radio.grid(row=0, column=1, sticky="w", padx=(12, 0))

        camera_row = tk.Frame(card, bg=self.PANEL)
        camera_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        camera_row.columnconfigure(1, weight=1)

        label_widget = tk.Label(
            camera_row, text=self._t("camera_index"), font=self.FONT_LABEL,
            fg=self.TEXT_DIM, bg=self.PANEL, width=10, anchor="w"
        )
        self._add_i18n(label_widget, "camera_index")
        label_widget.grid(row=0, column=0, sticky="w")

        self.camera_index_var = tk.IntVar(value=self.config.camera_index)
        tk.Spinbox(
            camera_row, from_=0, to=20, increment=1,
            textvariable=self.camera_index_var,
            font=self.FONT_MONO, bg=self.BORDER, fg=self.TEXT,
            insertbackground=self.ACCENT, relief="flat",
            width=6, justify="right"
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))

        switch_button = tk.Button(
            camera_row, text=self._t("switch_camera"),
            font=self.FONT_LABEL, fg=self.BG, bg=self.ACCENT,
            activeforeground=self.BG, activebackground="#67e8cf",
            relief="flat", cursor="hand2", pady=5,
            command=self._apply_camera_index
        )
        self._add_i18n(switch_button, "switch_camera")
        switch_button.grid(row=0, column=2, sticky="e", padx=(8, 0))

        mirror_var = tk.BooleanVar(value=self.config.camera_mirror)

        def toggle_mirror():
            self.config.camera_mirror = mirror_var.get()

        mirror_check = tk.Checkbutton(
            card, text=self._t("mirror_camera"),
            variable=mirror_var, command=toggle_mirror,
            font=self.FONT_LABEL,
            fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL,
            selectcolor=self.BORDER,
        )
        self._add_i18n(mirror_check, "mirror_camera")
        mirror_check.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

        self.window_var = tk.StringVar(value="")
        self.window_combo = ttk.Combobox(
            card, textvariable=self.window_var,
            state="readonly", font=self.FONT_LABEL
        )
        self.window_combo.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        btn_row = tk.Frame(card, bg=self.PANEL)
        btn_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        refresh_button = tk.Button(
            btn_row, text=self._t("refresh_windows"),
            font=self.FONT_LABEL, fg=self.TEXT, bg=self.BORDER,
            activeforeground=self.TEXT, activebackground="#3a405c",
            relief="flat", cursor="hand2", pady=5,
            command=self._refresh_window_list
        )
        self._add_i18n(refresh_button, "refresh_windows")
        refresh_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        apply_button = tk.Button(
            btn_row, text=self._t("use_selected_window"),
            font=self.FONT_LABEL, fg=self.BG, bg=self.ACCENT,
            activeforeground=self.BG, activebackground="#67e8cf",
            relief="flat", cursor="hand2", pady=5,
            command=self._apply_selected_window
        )
        self._add_i18n(apply_button, "use_selected_window")
        apply_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self._hint_label(
            parent,
            "source_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

        self._refresh_window_list()

    def _apply_camera_index(self):
        try:
            index = int(self.camera_index_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning(self._t("warn_title"), self._t("warn_camera_index"), parent=self.root)
            return

        index = max(0, min(20, index))
        self.camera_index_var.set(index)
        self.config.camera_index = index
        self.config.source_mode = "camera"
        self.source_mode_var.set("camera")
        self.config.status_message = self._t("status_switch_camera", index=index)

    def _refresh_window_list(self):
        self._window_choices = list_windows()
        labels = []
        for item in self._window_choices:
            width, height = item["size"]
            labels.append(f"{item['title']}  [{width}x{height}]")

        self.window_combo.configure(values=labels)
        if labels:
            self.window_combo.current(0)
            self.config.status_message = self._t("status_window_refreshed", count=len(labels))
        else:
            self.window_var.set("")
            self.config.status_message = self._t("status_no_windows")

    def _apply_selected_window(self):
        index = self.window_combo.current()
        if index < 0 or index >= len(self._window_choices):
            messagebox.showwarning(self._t("warn_title"), self._t("warn_select_window"), parent=self.root)
            return

        item = self._window_choices[index]
        self.config.source_window_hwnd = item["hwnd"]
        self.config.source_mode = "window"
        self.source_mode_var.set("window")
        self.config.status_message = self._t("status_source", title=item["title"])

    # ══════════════════════════════════════
    #  功能区：检测参数
    # ══════════════════════════════════════

    def _section_detection(self, parent):
        self._section_header(parent, "◈", "section_detection")
        self._slider_row(parent, "score_threshold", "score_threshold",
                         0.1, 1.0, 0.01, config_attr="score_threshold")
        self._slider_row(parent, "nms_threshold", "nms_threshold",
                         0.1, 1.0, 0.01, config_attr="nms_threshold")

        # 提示
        self._hint_label(
            parent,
            "detection_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

    # ══════════════════════════════════════
    #  功能区：识别阈值
    # ══════════════════════════════════════

    def _section_recognition(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◉", "section_recognition", self.ACCENT2)
        self._slider_row(parent, "match_threshold", "match_threshold",
                         0.05, 0.95, 0.01, config_attr="match_threshold")
        self._hint_label(
            parent,
            "recognition_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

    # ══════════════════════════════════════
    #  功能区：行为检测
    # ══════════════════════════════════════

    def _section_behavior(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◎", "section_behavior")
        self._precise_slider_row(parent, "ear_threshold", 0.05, 0.45, 0.005,
                                 "ear_threshold", fmt="{:.3f}")
        self._precise_slider_row(parent, "mar_threshold", 0.10, 0.90, 0.005,
                                 "mar_threshold", fmt="{:.3f}")
        self._hint_label(
            parent,
            "ear_hint"
        ).pack(fill="x", padx=18, pady=(0, 2))
        self._hint_label(
            parent,
            "mar_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))
        self._precise_slider_row(parent, "eye_seconds", 0.5, 10.0, 0.05,
                                 "eye_count_seconds", fmt="{:.2f}")
        self._precise_slider_row(parent, "mouth_seconds", 0.5, 10.0, 0.05,
                                 "mouth_count_seconds", fmt="{:.2f}")
        self._precise_slider_row(parent, "gaze_angle", 3.0, 35.0, 0.5,
                                 "gaze_angle_threshold", fmt="{:.1f}")
        self._int_slider_row(parent, "mouth_switch", 2, 12, "speak_motion")
        self._precise_slider_row(parent, "mic_threshold", 0.001, 0.200, 0.001,
                                 "audio_threshold", fmt="{:.3f}")
        self._audio_device_row(parent, "mic_input", "audio_input_device", "input")
        self._audio_device_row(parent, "audio_output", "audio_output_device", "output")
        self._audio_meter_row(parent)

        audio_var = tk.BooleanVar(value=self.config.enable_audio_speech)

        def toggle_audio_speech():
            self.config.enable_audio_speech = audio_var.get()

        audio_check = tk.Checkbutton(
            parent, text=self._t("audio_speech"),
            variable=audio_var, command=toggle_audio_speech,
            font=self.FONT_LABEL,
            fg=self.TEXT, bg=self.BG,
            activebackground=self.BG,
            selectcolor=self.BORDER,
        )
        self._add_i18n(audio_check, "audio_speech")
        audio_check.pack(fill="x", padx=18, pady=(4, 2))

        stats = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        stats.pack(fill="x", padx=18, pady=2)
        stats.columnconfigure(0, weight=1)
        stats.columnconfigure(1, weight=1)
        stats.columnconfigure(2, weight=1)

        self._stat_cell(stats, "eye_count", self.sv_eye_closed_count, 0)
        self._stat_cell(stats, "mouth_count", self.sv_mouth_open_count, 1)
        self._stat_cell(stats, "gaze_count", self.sv_gaze_direction_count, 2)

        self._hint_label(
            parent,
            "speech_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

        self._precise_slider_row(parent, "chat_warning_seconds", 5.0, 180.0, 1.0,
                                 "chat_warning_seconds", fmt="{:.0f}")
        self._precise_slider_row(parent, "sleep_warning_seconds", 5.0, 300.0, 1.0,
                                 "sleep_warning_seconds", fmt="{:.0f}")

        warning_card = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        warning_card.pack(fill="x", padx=18, pady=(4, 2))
        warning_card.columnconfigure(1, weight=1)
        self._entry_row(warning_card, 0, "API Key", "elevenlabs_api_key", show="*")
        self.warning_prefix_entry, self.warning_prefix_var = self._entry_row(
            warning_card,
            1,
            "warning_prefix",
            "warning_prefix_template",
        )
        self._warning_prefix_tokens_row(warning_card, 2)
        self.elevenlabs_status_var = tk.StringVar(value="")
        self.elevenlabs_model_var = tk.StringVar(value=self.config.elevenlabs_model_id)
        self.elevenlabs_voice_var = tk.StringVar(value=self.config.elevenlabs_voice_id)
        self.elevenlabs_model_choices = {}
        self.elevenlabs_voice_choices = {}

        self._elevenlabs_combo_row(
            warning_card,
            3,
            "voice_model",
            self.elevenlabs_model_var,
            "elevenlabs_model_id",
            "elevenlabs_model_combo",
        )
        self._elevenlabs_combo_row(
            warning_card,
            4,
            "voice",
            self.elevenlabs_voice_var,
            "elevenlabs_voice_id",
            "elevenlabs_voice_combo",
        )
        self._embedded_precise_slider_row(
            warning_card,
            5,
            "voice_speed",
            0.7,
            1.2,
            0.01,
            "elevenlabs_speed",
            fmt="{:.2f}",
        )
        self._embedded_precise_slider_row(
            warning_card,
            6,
            "voice_pitch",
            0.75,
            1.35,
            0.01,
            "elevenlabs_pitch",
            fmt="{:.2f}",
        )

        btn_row = tk.Frame(warning_card, bg=self.PANEL)
        btn_row.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        fetch_button = tk.Button(
            btn_row,
            text=self._t("fetch_voice_options"),
            font=self.FONT_LABEL,
            fg=self.BG,
            bg=self.ACCENT,
            activeforeground=self.BG,
            activebackground="#67e8cf",
            relief="flat",
            cursor="hand2",
            pady=4,
            command=self._refresh_elevenlabs_options,
        )
        self._add_i18n(fetch_button, "fetch_voice_options")
        fetch_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        tk.Label(
            btn_row,
            textvariable=self.elevenlabs_status_var,
            font=self.FONT_SMALL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            anchor="w",
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        warning_words_label = tk.Label(
            warning_card,
            text=self._t("user_warning_words"),
            font=self.FONT_LABEL,
            fg=self.TEXT_DIM,
            bg=self.PANEL,
            anchor="w",
        )
        self._add_i18n(warning_words_label, "user_warning_words")
        warning_words_label.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        self.warning_words_frame = tk.Frame(warning_card, bg=self.PANEL)
        self.warning_words_frame.grid(row=9, column=0, columnspan=2, sticky="ew")
        self.warning_words_frame.columnconfigure(1, weight=1)
        self._language_refreshers.append(self._render_warning_word_rows)
        self._render_warning_word_rows()
        self.root.after(500, self._refresh_elevenlabs_options)

        self.behavior_stats_label = tk.Label(
            parent,
            textvariable=self.sv_behavior_stats,
            font=self.FONT_SMALL,
            fg=self.TEXT,
            bg=self.PANEL,
            anchor="w",
            justify="left",
            wraplength=max(260, self.config.panel_width - 90),
            padx=12,
            pady=8,
        )
        self.behavior_stats_label.pack(fill="x", padx=18, pady=(4, 2))

        action_row = tk.Frame(parent, bg=self.BG)
        action_row.pack(fill="x", padx=18, pady=(2, 4))
        reset_button = tk.Button(
            action_row,
            text=self._t("reset_stats"),
            font=self.FONT_LABEL,
            fg=self.TEXT,
            bg=self.BORDER,
            activeforeground=self.TEXT,
            activebackground="#3a405c",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=5,
            command=self._reset_behavior_stats,
        )
        self._add_i18n(reset_button, "reset_stats")
        reset_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        export_button = tk.Button(
            action_row,
            text=self._t("export_txt"),
            font=self.FONT_LABEL,
            fg=self.BG,
            bg=self.ACCENT,
            activeforeground=self.BG,
            activebackground="#67e8cf",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=5,
            command=self._export_behavior_stats,
        )
        self._add_i18n(export_button, "export_txt")
        export_button.pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._hint_label(
            parent,
            "warning_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

    # ══════════════════════════════════════
    #  功能区：性能控制
    # ══════════════════════════════════════

    def _section_performance(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◫", "section_performance")

        self._int_slider_row(parent, "analysis_interval", 1, 10, "analysis_interval")

        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        row.pack(fill="x", padx=18, pady=2)

        behavior_var = tk.BooleanVar(value=self.config.enable_behavior)
        unavailable_reason = self.config.behavior_unavailable_reason

        def toggle_behavior():
            if self.config.behavior_unavailable_reason:
                behavior_var.set(False)
                self.config.enable_behavior = False
                self.config.status_message = self.config.behavior_unavailable_reason
                return
            self.config.enable_behavior = behavior_var.get()

        behavior_check = tk.Checkbutton(
            row, text=self._t("enable_behavior"),
            variable=behavior_var, command=toggle_behavior,
            font=self.FONT_LABEL,
            fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL,
            selectcolor=self.BORDER,
        )
        self._add_i18n(behavior_check, "enable_behavior")
        behavior_check.pack(side="left")
        if unavailable_reason:
            behavior_var.set(False)
            behavior_check.configure(state="disabled")
            self._hint_label(
                parent,
                self._t("behavior_unavailable", reason=unavailable_reason)
            ).pack(fill="x", padx=18, pady=(0, 4))

        self._hint_label(
            parent,
            "performance_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

    # ══════════════════════════════════════
    #  功能区：显示控制
    # ══════════════════════════════════════

    def _section_display(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◧", "section_display")

        mode_row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        mode_row.pack(fill="x", padx=18, pady=2)
        mode_label = tk.Label(
            mode_row, text=self._t("window_mode"), font=self.FONT_LABEL,
            fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
        )
        self._add_i18n(mode_label, "window_mode")
        mode_label.pack(side="left")

        self.window_mode_var = tk.StringVar(value=self.config.window_mode)

        def apply_window_mode():
            self.config.window_mode = self.window_mode_var.get()
            self._apply_window_mode()

        windowed_radio = tk.Radiobutton(
            mode_row, text=self._t("windowed"), value="windowed",
            variable=self.window_mode_var, command=apply_window_mode,
            font=self.FONT_LABEL, fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL, selectcolor=self.BORDER,
        )
        self._add_i18n(windowed_radio, "windowed")
        windowed_radio.pack(side="left", padx=(0, 8))
        fullscreen_radio = tk.Radiobutton(
            mode_row, text=self._t("fullscreen"), value="borderless_fullscreen",
            variable=self.window_mode_var, command=apply_window_mode,
            font=self.FONT_LABEL, fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL, selectcolor=self.BORDER,
        )
        self._add_i18n(fullscreen_radio, "fullscreen")
        fullscreen_radio.pack(side="left")

        size_row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        size_row.pack(fill="x", padx=18, pady=2)
        size_label = tk.Label(
            size_row, text=self._t("fixed_size"), font=self.FONT_LABEL,
            fg=self.TEXT_DIM, bg=self.PANEL, width=14, anchor="w"
        )
        self._add_i18n(size_label, "fixed_size")
        size_label.grid(row=0, column=0, sticky="nw")
        size_grid = tk.Frame(size_row, bg=self.PANEL)
        size_grid.grid(row=0, column=1, sticky="ew")
        presets = [(600, 600), (800, 800), (1080, 720), (1000, 1000), (1920, 1080)]
        for idx, (width, height) in enumerate(presets):
            tk.Button(
                size_grid,
                text=f"{width}x{height}",
                font=self.FONT_SMALL,
                fg=self.TEXT,
                bg=self.BORDER,
                activeforeground=self.TEXT,
                activebackground="#3a405c",
                relief="flat",
                cursor="hand2",
                padx=8,
                pady=4,
                command=lambda w=width, h=height: self._set_window_size(w, h),
            ).grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
        size_grid.columnconfigure(0, weight=1)
        size_grid.columnconfigure(1, weight=1)

        row = tk.Frame(parent, bg=self.PANEL, padx=12, pady=8)
        row.pack(fill="x", padx=18, pady=2)

        lm_var = tk.BooleanVar(value=self.config.show_landmarks)

        def toggle_lm():
            self.config.show_landmarks = lm_var.get()

        landmarks_check = tk.Checkbutton(
            row, text=self._t("show_landmarks"),
            variable=lm_var, command=toggle_lm,
            font=self.FONT_LABEL,
            fg=self.TEXT, bg=self.PANEL,
            activebackground=self.PANEL,
            selectcolor=self.BORDER,
        )
        self._add_i18n(landmarks_check, "show_landmarks")
        landmarks_check.pack(side="left")

    # ══════════════════════════════════════
    #  功能区：捕获尺寸
    # ══════════════════════════════════════

    def _section_capture(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "▣", "section_capture")

        self._number_entry_row(parent, "width", "capture_width", 400, 3840)
        self._number_entry_row(parent, "height", "capture_height", 400, 2560)
        self._precise_slider_row(parent, "face_width_cm", 10.0, 24.0, 0.5,
                                 "distance_face_width_cm", fmt="{:.1f}")
        self._precise_slider_row(parent, "focal_px", 300.0, 1600.0, 10.0,
                                 "distance_focal_px", fmt="{:.0f}")

        self._hint_label(
            parent,
            "capture_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

        self._hint_label(
            parent,
            "distance_hint"
        ).pack(fill="x", padx=18, pady=(0, 4))

    # ══════════════════════════════════════
    #  功能区：注册新人脸
    # ══════════════════════════════════════

    def _section_face_focus(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◌", "section_face_focus", self.ACCENT2)

        self.face_focus_card = tk.Frame(parent, bg=self.PANEL, padx=10, pady=10)
        self.face_focus_card.pack(fill="x", padx=18, pady=(2, 8))
        self._render_face_focus_list(force=True)

    def _load_face_name_map(self):
        try:
            with open("face_map.json", "r", encoding="utf-8") as f:
                cn_to_en = json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
        return {en: cn for cn, en in cn_to_en.items()}

    def _scan_registered_faces(self):
        items = []
        seen = set()
        for face in self.config.recognized_faces:
            face_id = str(face.get("id", ""))
            if not face_id or face_id == "Unknown" or face_id in seen:
                continue
            seen.add(face_id)
            name = str(face.get("name") or face_id)
            path = str(face.get("path") or os.path.join("faces", f"{face_id}.jpg"))
            mtime = 0
            if os.path.exists(path):
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = 0
            items.append({
                "id": face_id,
                "name": name,
                "path": path,
                "mtime": mtime,
            })
        return items

    def _render_face_focus_list(self, force=False):
        if not hasattr(self, "face_focus_card"):
            return

        faces = self._scan_registered_faces()
        signature = tuple((item["id"], item["path"], item["mtime"]) for item in faces)
        selected_id = self.config.focus_face_id
        visible_ids = {item["id"] for item in faces}
        if selected_id and selected_id not in visible_ids:
            self.config.focus_face_id = ""
            selected_id = ""
        if not force and signature == self._faces_signature:
            self._update_face_focus_styles()
            return
        self._faces_signature = signature

        for child in self.face_focus_card.winfo_children():
            child.destroy()
        self._face_tiles.clear()
        self._face_photos.clear()

        if not faces:
            tk.Label(
                self.face_focus_card,
                text=self._t("no_focused_faces"),
                font=self.FONT_SMALL,
                fg=self.TEXT_DIM,
                bg=self.PANEL,
                anchor="w",
            ).pack(fill="x")
            return

        grid = tk.Frame(self.face_focus_card, bg=self.PANEL)
        grid.pack(fill="x")
        columns = 4
        for idx, item in enumerate(faces):
            tile = tk.Frame(
                grid,
                bg=self.BORDER if item["id"] == selected_id else self.PANEL,
                padx=4,
                pady=4,
                cursor="hand2",
            )
            tile.grid(row=idx // columns, column=idx % columns, padx=4, pady=4, sticky="n")

            try:
                img = Image.open(item["path"]).convert("RGB")
                img.thumbnail((64, 64))
                photo = ImageTk.PhotoImage(img)
            except Exception:
                photo = None

            if photo is not None:
                img_label = tk.Label(tile, image=photo, bg=tile["bg"], cursor="hand2")
                img_label.pack()
                self._face_photos[item["id"]] = photo
            else:
                img_label = tk.Label(
                    tile,
                    text="?",
                    font=(self.UI_FONT, 18, "bold"),
                    fg=self.TEXT_DIM,
                    bg=tile["bg"],
                    width=5,
                    height=3,
                    cursor="hand2",
                )
                img_label.pack()

            name_label = tk.Label(
                tile,
                text=item["name"],
                font=self.FONT_SMALL,
                fg=self.TEXT,
                bg=tile["bg"],
                width=8,
                anchor="center",
                cursor="hand2",
            )
            name_label.pack(fill="x", pady=(3, 0))

            def on_click(_event=None, face_id=item["id"]):
                self._toggle_focus_face(face_id)

            tile.bind("<Button-1>", on_click)
            img_label.bind("<Button-1>", on_click)
            name_label.bind("<Button-1>", on_click)
            self._face_tiles[item["id"]] = (tile, img_label, name_label)

    def _toggle_focus_face(self, face_id):
        if self.config.focus_face_id == face_id:
            self.config.focus_face_id = ""
            self.config.status_message = self._t("status_focus_all")
        else:
            self.config.focus_face_id = face_id
            self.config.status_message = self._t("status_focus", face_id=face_id)
        self._update_face_focus_styles()

    def _update_face_focus_styles(self):
        selected_id = self.config.focus_face_id
        for face_id, widgets in self._face_tiles.items():
            bg = self.BORDER if face_id == selected_id else self.PANEL
            for widget in widgets:
                widget.configure(bg=bg)

    def _section_register(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "✦", "section_register", "#f7c948")

        # 说明
        self._hint_label(
            parent,
            "register_hint"
        ).pack(fill="x", padx=18, pady=(0, 6))

        # ── 按钮 ──
        btn_frame = tk.Frame(parent, bg=self.BG)
        btn_frame.pack(fill="x", padx=18, pady=(4, 4))

        self.btn_register = tk.Button(
            btn_frame,
            text=self._t("take_photo"),
            font=(self.UI_FONT, 10, "bold"),
            fg=self.BG, bg="#f7c948",
            activeforeground=self.BG,
            activebackground="#ffe680",
            relief="flat", cursor="hand2", pady=8,
            command=self._on_register
        )
        self._add_i18n(self.btn_register, "take_photo")
        self.btn_register.pack(fill="x")

        # 注册反馈
        self.reg_status_var = tk.StringVar(value="")
        self.reg_label = tk.Label(
            parent, textvariable=self.reg_status_var,
            font=self.FONT_SMALL, fg=self.SUCCESS, bg=self.BG, anchor="w"
        )
        self.reg_label.pack(fill="x", padx=18, pady=(2, 0))

    def _on_register(self):
        self.config.capture_request = True
        self.reg_status_var.set(self._t("register_capturing"))
        self.reg_label.config(fg="#f7c948")
        self.btn_register.config(state="disabled")

        self.root.after(4000, self._check_reg_timeout)

    def _check_reg_timeout(self):
        err = self.config.capture_error
        if err:
            self.config.capture_error = ""
            self.reg_status_var.set(f"✗ {err}")
            self.reg_label.config(fg=self.DANGER)
            self.btn_register.config(state="normal")
        elif self.config.capture_request:
            self.reg_status_var.set(self._t("register_timeout"))
            self.reg_label.config(fg=self.DANGER)
            self.btn_register.config(state="normal")

    def notify_register_done(self, success: bool, msg: str):
        """由 main.py 调用，通知注册结果（通过 after 回调保证线程安全）"""
        def _update():
            if success:
                self.reg_status_var.set(f"✓ {msg}")
                self.reg_label.config(fg=self.SUCCESS)
            else:
                self.reg_status_var.set(f"✗ {msg}")
                self.reg_label.config(fg=self.DANGER)
            self.btn_register.config(state="normal")
        self.root.after(0, _update)

    # ══════════════════════════════════════
    #  功能区：运行状态
    # ══════════════════════════════════════

    def _section_status(self, parent):
        self._divider(parent, padx=18)
        self._section_header(parent, "◌", "section_status", self.TEXT_DIM)

        card = tk.Frame(parent, bg=self.PANEL, padx=14, pady=10)
        card.pack(fill="x", padx=18, pady=(2, 16))

        def _row(label, var):
            f = tk.Frame(card, bg=self.PANEL)
            f.pack(fill="x", pady=2)
            label_widget = tk.Label(f, text=self._t(label), font=self.FONT_LABEL,
                     fg=self.TEXT_DIM, bg=self.PANEL, width=10, anchor="w"
                     )
            if label in self.I18N["zh"]:
                self._add_i18n(label_widget, label)
            label_widget.pack(side="left")
            tk.Label(f, textvariable=var, font=self.FONT_MONO,
                     fg=self.TEXT, bg=self.PANEL
                     ).pack(side="left")

        self.sv_faces = tk.StringVar(value="0")
        self.sv_fps   = tk.StringVar(value="—")
        self.sv_msg   = tk.StringVar(value=self._t("waiting_connection"))
        _row("face_db_size", self.sv_faces)
        _row("distance", self.sv_distance)
        _row("eye_count", self.sv_eye_closed_count)
        _row("mouth_count", self.sv_mouth_open_count)
        _row("gaze_short", self.sv_gaze_direction_count)
        _row("FPS", self.sv_fps)

        msg_label = self._hint_label(card, "", bg=self.PANEL)
        msg_label.configure(textvariable=self.sv_msg)
        msg_label.pack(fill="x", pady=(4, 0))

        exit_button = tk.Button(
            card, text=self._t("exit_program"),
            font=(self.UI_FONT, 10, "bold"),
            fg=self.TEXT, bg=self.BORDER,
            activeforeground=self.TEXT,
            activebackground="#3a405c",
            relief="flat", cursor="hand2", pady=7,
            command=self._request_exit
        )
        self._add_i18n(exit_button, "exit_program")
        exit_button.pack(fill="x", pady=(10, 0))

    # ══════════════════════════════════════
    #  状态轮询（每 500ms 从 config 读取）
    # ══════════════════════════════════════

    def _start_status_poll(self):
        def poll():
            if self._closing:
                return
            if self.config.exit_requested:
                self._request_exit()
                return
            self.sv_faces.set(str(self.config.face_count))
            self.sv_eye_closed_count.set(str(self.config.eye_closed_count))
            self.sv_mouth_open_count.set(str(self.config.mouth_open_count))
            self.sv_gaze_direction_count.set(str(self.config.gaze_direction_count))
            distance = float(self.config.current_distance_cm)
            self.sv_distance.set(f"{distance:.0f} cm" if distance > 0 else "--")
            self._update_audio_meter()
            self._render_behavior_stats()
            self._render_face_focus_list()
            self.sv_msg.set(self.config.status_message or self._t("running"))
            self.root.after(500, poll)
        self.root.after(500, poll)

    # ══════════════════════════════════════


    # ══════════════════════════════════════
    #  S 键注册对话框 + 轮询
    # ══════════════════════════════════════

    def set_registration_callback(self, callback):
        self._reg_callback = callback

    def _start_pending_face_poll(self):
        def poll():
            if self._closing:
                return
            if self.config.exit_requested:
                self._request_exit()
                return
            temp = self.config.pending_face_path
            if temp is not None and os.path.exists(temp) and not self._reg_dialog_open:
                self._reg_dialog_open = True
                self.reg_status_var.set(self._t("register_ready"))
                self.reg_label.config(fg="#f7c948")
                self.root.after(0, self._open_s_registration_dialog)
            self.root.after(500, poll)
        self.root.after(500, poll)

    def _open_s_registration_dialog(self):
        temp_path = self.config.pending_face_path
        if not temp_path or not os.path.exists(temp_path):
            self.config.pending_face_path = None
            self._reg_dialog_open = False
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(self._t("register_dialog_title"))
        dialog.configure(bg=self.PANEL)
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        try:
            img = Image.open(temp_path)
            img.thumbnail((180, 180))
            photo = ImageTk.PhotoImage(img)
            img_label = tk.Label(dialog, image=photo, bg=self.PANEL)
            img_label.image = photo
            img_label.pack(pady=(14, 6))
        except Exception:
            pass

        tk.Label(dialog, text=self._t("register_question"),
                 font=self.FONT_TITLE, fg=self.ACCENT, bg=self.PANEL
                 ).pack(pady=(4, 8))

        card = tk.Frame(dialog, bg=self.PANEL, padx=14, pady=8)
        card.pack(fill="x", padx=14)

        tk.Label(card, text=self._t("register_id"), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL
                 ).grid(row=0, column=0, sticky="w", pady=3)
        entry_en = tk.Entry(card, font=self.FONT_LABEL, bg=self.BORDER,
                            fg=self.TEXT, insertbackground=self.ACCENT,
                            relief="flat", width=22)
        entry_en.grid(row=0, column=1, padx=(8, 0), pady=3, sticky="ew")

        tk.Label(card, text=self._t("register_name"), font=self.FONT_LABEL,
                 fg=self.TEXT_DIM, bg=self.PANEL
                 ).grid(row=1, column=0, sticky="w", pady=3)
        entry_cn = tk.Entry(card, font=self.FONT_LABEL, bg=self.BORDER,
                            fg=self.TEXT, insertbackground=self.ACCENT,
                            relief="flat", width=22)
        entry_cn.grid(row=1, column=1, padx=(8, 0), pady=3, sticky="ew")
        card.columnconfigure(1, weight=1)

        btn_frame = tk.Frame(dialog, bg=self.PANEL)
        btn_frame.pack(fill="x", padx=14, pady=(8, 14))

        def on_confirm():
            en = entry_en.get().strip()
            cn = entry_cn.get().strip()
            if not en:
                messagebox.showwarning(self._t("warn_title"), self._t("warn_enter_id"), parent=dialog); return
            if not cn:
                messagebox.showwarning(self._t("warn_title"), self._t("warn_enter_name"), parent=dialog); return
            if not self._is_valid_en_id(en):
                messagebox.showwarning(self._t("warn_title"), self._t("warn_invalid_id"), parent=dialog); return

            final_path = os.path.join("faces", f"{en}.jpg")
            try:
                if os.path.exists(final_path):
                    os.remove(final_path)
                os.rename(temp_path, final_path)
            except Exception as e:
                messagebox.showerror(self._t("error_title"), self._t("error_save_file", error=e), parent=dialog); return

            self.config.pending_face_path = None
            if hasattr(self, '_reg_callback') and self._reg_callback:
                self._reg_callback(en, cn)
            self._render_warning_word_rows()
            self.reg_status_var.set(self._t("register_done", name=cn, id=en))
            self.reg_label.config(fg=self.SUCCESS)
            self.btn_register.config(state="normal")
            dialog.destroy()
            self._reg_dialog_open = False

        def on_cancel():
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass
            self.config.pending_face_path = None
            dialog.destroy()
            self.btn_register.config(state="normal")
            self._reg_dialog_open = False

        tk.Button(btn_frame, text=self._t("register_confirm"),
                  font=(self.UI_FONT, 10, "bold"),
                  fg=self.BG, bg="#f7c948", relief="flat",
                  cursor="hand2", padx=10, pady=4,
                  command=on_confirm
                  ).pack(side="left", padx=(0, 6))

        tk.Button(btn_frame, text=self._t("cancel"),
                  font=(self.UI_FONT, 10),
                  fg=self.TEXT, bg=self.BORDER, relief="flat",
                  cursor="hand2", padx=10, pady=4,
                  command=on_cancel
                  ).pack(side="right")

        dialog.protocol("WM_DELETE_WINDOW", on_cancel)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self._remember_window_size()
            self._closing = True
            try:
                self.root.destroy()
            except tk.TclError:
                pass
