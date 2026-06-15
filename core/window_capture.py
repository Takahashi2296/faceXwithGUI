import ctypes
from ctypes import wintypes

import cv2
import numpy as np
from PIL import ImageGrab

try:
    import dxcam
except ImportError:
    dxcam = None

try:
    import mss
except ImportError:
    mss = None


user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi
_dx_camera = None
_mss_instance = None
DWMWA_EXTENDED_FRAME_BOUNDS = 9


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def list_windows():
    windows = []

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        rect = get_window_rect(hwnd)
        if rect is None:
            return True

        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width < 80 or height < 60:
            return True

        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if title:
            windows.append({
                "hwnd": int(hwnd),
                "title": title,
                "size": (width, height),
            })
        return True

    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(callback)
    user32.EnumWindows(enum_proc, 0)
    return windows


def capture_window(hwnd):
    hwnd = wintypes.HWND(int(hwnd))

    rect = get_window_rect(hwnd)
    if rect is None:
        return None

    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None

    return _capture_visible_rect(rect)


def get_window_rect(hwnd):
    rect = RECT()
    if dwmapi.DwmGetWindowAttribute(
        hwnd,
        DWMWA_EXTENDED_FRAME_BOUNDS,
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    ) == 0:
        return rect

    if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return rect
    return None


def _capture_visible_rect(rect):
    if mss is not None:
        try:
            global _mss_instance
            if _mss_instance is None:
                _mss_instance = mss.mss()
            shot = _mss_instance.grab({
                "left": rect.left,
                "top": rect.top,
                "width": rect.right - rect.left,
                "height": rect.bottom - rect.top,
            })
            image = np.asarray(shot)
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        except Exception:
            _mss_instance = None

    frame = _capture_with_dxcam(rect)
    if frame is not None:
        return frame

    try:
        image = ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom))
    except Exception:
        return None
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _capture_with_dxcam(rect):
    global _dx_camera

    if dxcam is None:
        return None

    if _dx_camera is None:
        try:
            _dx_camera = dxcam.create(output_color="BGR")
        except Exception:
            _dx_camera = None
            return None

    try:
        return _dx_camera.grab(region=(rect.left, rect.top, rect.right, rect.bottom))
    except Exception:
        _dx_camera = None
        return None
