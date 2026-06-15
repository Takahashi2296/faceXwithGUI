import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import json
import io
import wave
import hashlib
import re


class ElevenLabsWarningPlayer:
    def __init__(self):
        self._lock = threading.Lock()
        self._last_played = {}

    def warn(
        self,
        api_key,
        voice_id,
        text,
        key,
        model_id="",
        speed=1.0,
        pitch=1.0,
        cache_id=None,
        cooldown_seconds=10.0,
    ):
        api_key = (api_key or "").strip()
        voice_id = (voice_id or "").strip()
        text = (text or "").strip()
        if not api_key or not voice_id or not text:
            return False, "ElevenLabs 配置不完整"

        now = time.time()
        with self._lock:
            last = self._last_played.get(key, 0.0)
            if now - last < cooldown_seconds:
                return False, "告警冷却中"
            self._last_played[key] = now

        threading.Thread(
            target=self._synthesize_and_play,
            args=(api_key, voice_id, text, model_id, speed, pitch, cache_id),
            daemon=True,
        ).start()
        return True, ""

    def _synthesize_and_play(self, api_key, voice_id, text, model_id, speed, pitch, cache_id):
        sample_rate = 16000
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            "?output_format=pcm_16000"
        )
        model_id = (model_id or "eleven_multilingual_v2").strip()
        speed = max(0.7, min(1.2, float(speed or 1.0)))
        pitch = max(0.75, min(1.35, float(pitch or 1.0)))
        cache_path = _cache_path(cache_id)
        signature = _cache_signature(text, model_id, voice_id, speed, pitch)
        if cache_path and _cache_matches(cache_path, signature):
            self._play_wav_file(cache_path)
            return

        payload = (
            '{"text": '
            + _json_string(text)
            + ', "model_id": '
            + _json_string(model_id)
            + ', '
            + '"voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "speed": '
            + _json_string(speed)
            + "}}"
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Accept": "audio/pcm",
                "Content-Type": "application/json",
                "xi-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                audio = response.read()
            if not audio:
                return
            wav_audio = _pcm_to_wav(audio, int(sample_rate * pitch))
            if cache_path:
                _write_cache(cache_path, signature, wav_audio)
                self._play_wav_file(cache_path)
            else:
                self._play_wav_audio(wav_audio)
        except (OSError, urllib.error.URLError, ValueError):
            return

    def _play_pcm(self, pcm_audio, sample_rate, pitch):
        wav_audio = _pcm_to_wav(pcm_audio, int(sample_rate * pitch))
        self._play_wav_audio(wav_audio)

    def _play_wav_audio(self, wav_audio):
        if os.name == "nt":
            import winsound

            winsound.PlaySound(wav_audio, winsound.SND_MEMORY)
            return

        fd, path = tempfile.mkstemp(prefix="facex_warning_", suffix=".wav")
        with os.fdopen(fd, "wb") as f:
            f.write(wav_audio)
        self._play_file(path)

    def _play_wav_file(self, path):
        if os.name == "nt":
            import winsound

            winsound.PlaySound(path, winsound.SND_FILENAME)
            return
        self._play_file(path)

    def _play_file(self, path):
        if os.name == "nt":
            os.startfile(path)
            return
        subprocess.Popen(
            ["xdg-open", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _json_string(value):
    return json.dumps(value, ensure_ascii=False)


def _pcm_to_wav(pcm_audio, sample_rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_audio)
    return buffer.getvalue()


def _cache_signature(text, model_id, voice_id, speed, pitch):
    raw = json.dumps(
        {
            "text": text,
            "model_id": model_id,
            "voice_id": voice_id,
            "speed": round(float(speed), 4),
            "pitch": round(float(pitch), 4),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_path(cache_id):
    if not cache_id:
        return None
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(cache_id)).strip("._")
    if not safe:
        return None
    root = os.path.join(os.getcwd(), "tts_cache")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{safe}.wav")


def _cache_meta_path(cache_path):
    return f"{cache_path}.json"


def _cache_matches(cache_path, signature):
    meta_path = _cache_meta_path(cache_path)
    if not os.path.exists(cache_path) or not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f).get("signature") == signature
    except (OSError, json.JSONDecodeError):
        return False


def _write_cache(cache_path, signature, wav_audio):
    with open(cache_path, "wb") as f:
        f.write(wav_audio)
    with open(_cache_meta_path(cache_path), "w", encoding="utf-8") as f:
        json.dump({"signature": signature}, f, ensure_ascii=False, indent=2)


def fetch_elevenlabs_models(api_key):
    data = _request_json("https://api.elevenlabs.io/v1/models", api_key)
    models = data if isinstance(data, list) else data.get("models", [])
    items = []
    for item in models:
        model_id = item.get("model_id") or item.get("id")
        name = item.get("name") or model_id
        if model_id:
            items.append({"id": model_id, "name": name})
    return items


def fetch_elevenlabs_voices(api_key):
    data = _request_json("https://api.elevenlabs.io/v1/voices", api_key)
    voices = data.get("voices", []) if isinstance(data, dict) else []
    items = []
    for item in voices:
        voice_id = item.get("voice_id") or item.get("id")
        name = item.get("name") or voice_id
        if voice_id:
            items.append({"id": voice_id, "name": name})
    return items


def _request_json(url, api_key):
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "xi-api-key": (api_key or "").strip(),
        },
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))
