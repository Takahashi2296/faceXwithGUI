from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

MODELS = [
    {
        "name": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "min_bytes": 200_000,
    },
    {
        "name": "face_recognition_sface_2021dec.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "min_bytes": 30_000_000,
    },
    {
        "name": "lbfmodel.yaml",
        "url": "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml",
        "min_bytes": 50_000_000,
    },
]


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def download(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".download")
    if tmp.exists():
        tmp.unlink()

    def report(block_count: int, block_size: int, total_size: int) -> None:
        downloaded = block_count * block_size
        if total_size > 0:
            percent = min(downloaded / total_size * 100, 100)
            sys.stdout.write(
                f"\r  {format_size(min(downloaded, total_size))} / "
                f"{format_size(total_size)} ({percent:5.1f}%)"
            )
        else:
            sys.stdout.write(f"\r  {format_size(downloaded)}")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=report)
    sys.stdout.write("\n")
    tmp.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download required faceX model files.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="download again even when the model file already exists",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)

    for model in MODELS:
        target = MODEL_DIR / model["name"]
        min_bytes = model["min_bytes"]

        if target.exists() and not args.force:
            size = target.stat().st_size
            if size >= min_bytes:
                print(f"[skip] {model['name']} already exists ({format_size(size)})")
                continue
            print(f"[warn] {model['name']} is too small; downloading again")

        print(f"[download] {model['name']}")
        try:
            download(model["url"], target)
        except Exception as exc:
            print(f"[error] failed to download {model['name']}: {exc}")
            return 1

        size = target.stat().st_size
        if size < min_bytes:
            print(
                f"[error] {model['name']} downloaded as {format_size(size)}, "
                "which is smaller than expected"
            )
            return 1

        print(f"[ok] {model['name']} ({format_size(size)})")

    print("[done] all model files are ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
