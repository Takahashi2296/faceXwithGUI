import threading

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None


class AudioLevelMonitor:
    def __init__(self, samplerate=16000, blocksize=1024, device=None):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.device = device
        self._level = 0.0
        self._lock = threading.Lock()
        self._stream = None
        self.available = sd is not None
        self.error = ""

    @property
    def level(self):
        with self._lock:
            return self._level

    def start(self):
        if sd is None:
            self.error = "未安装 sounddevice"
            return False
        if self._stream is not None:
            return True
        try:
            self._stream = sd.InputStream(
                device=self.device,
                channels=1,
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                callback=self._callback,
            )
            self._stream.start()
            self.available = True
            self.error = ""
            return True
        except Exception as exc:
            self._stream = None
            self.available = False
            self.error = str(exc)
            return False

    def stop(self):
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
        finally:
            self._stream = None

    def _callback(self, indata, _frames, _time_info, status):
        if status:
            self.error = str(status)
        rms = float(np.sqrt(np.mean(np.square(indata), dtype=np.float64)))
        with self._lock:
            self._level = rms

    def set_device(self, device):
        if self.device == device:
            return self.start()
        was_running = self._stream is not None
        self.stop()
        self.device = device
        if was_running:
            return self.start()
        return True


def list_audio_devices(kind=None):
    if sd is None:
        return []
    try:
        devices = sd.query_devices()
    except Exception:
        return []

    result = []
    for index, device in enumerate(devices):
        if kind == "input" and int(device.get("max_input_channels", 0)) <= 0:
            continue
        if kind == "output" and int(device.get("max_output_channels", 0)) <= 0:
            continue
        result.append({
            "index": index,
            "name": str(device.get("name", f"Device {index}")),
            "inputs": int(device.get("max_input_channels", 0)),
            "outputs": int(device.get("max_output_channels", 0)),
        })
    return result


def audio_backend_status():
    if sd is None:
        return "未安装 sounddevice"
    try:
        sd.query_hostapis()
    except Exception as exc:
        return f"音频后端不可用：{exc}"
    return ""
