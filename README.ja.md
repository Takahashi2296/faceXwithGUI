# faceX with GUI

[中文](README.md) | 日本語

faceX with GUI は、OpenCV と Tkinter を使った顔認識・行動通知ツールです。カメラまたはウィンドウキャプチャ、顔登録、まばたき・口の開き・視線などの行動検出に対応し、必要に応じて ElevenLabs による音声通知も利用できます。

## 機能

- 顔検出と顔認識
- GUI パラメーターパネル
- カメラまたは指定ウィンドウのキャプチャ
- まばたき、口の開き、視線方向などの行動分析
- 音声入力レベルの監視
- ElevenLabs 音声通知の設定
- 中国語と日本語の画面テキスト

## 必要環境

- Windows
- Python 3.11 推奨
- カメラ、またはキャプチャ可能なウィンドウ

## インストール

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_models.py
```

## 実行

```powershell
python main.py
```

初回実行前に `python download_models.py` を実行して、OpenCV のモデルファイルをダウンロードしてください。モデルは `models/` に保存され、このディレクトリは Git にコミットされません。

## 設定

アプリはローカルの `config.json` を読み込みます。このファイルには ElevenLabs API Key、デバイス番号、個人設定が含まれる可能性があるため、`.gitignore` により Git には追加されません。

音声通知を使う場合は、GUI で ElevenLabs API Key を入力するか、ローカルで `config.json` を作成してください。実際の API Key をソースコードに書いたり Git にコミットしたりしないでください。

## ローカルデータ

以下はデフォルトでコミット対象外です。

- `.venv/`
- `config.json`
- `models/`
- `faces/`
- `tts_cache/`
- `face_map.json`

## ライセンス

このプロジェクトは MIT License で公開されています。詳細は [LICENSE](LICENSE) を参照してください。
