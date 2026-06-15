# faceX with GUI

中文 | [日本語](README.ja.md)

faceX with GUI 是一个基于 OpenCV 和 Tkinter 的人脸识别与行为提醒工具。它支持摄像头或窗口画面捕获、人脸注册、眨眼/张嘴/视线等行为检测，并可选通过 ElevenLabs 进行语音提醒。

## 功能

- 人脸检测与识别
- GUI 参数面板
- 摄像头或指定窗口捕获
- 眨眼、张嘴、视线方向等行为分析
- 音频输入监测
- ElevenLabs 语音提醒配置
- 中文和日文界面文本

## 环境要求

- Windows
- Python 3.11 推荐
- 摄像头或可捕获的窗口

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_models.py
```

## 运行

```powershell
python main.py
```

首次运行前请先执行 `python download_models.py` 下载 OpenCV 模型文件。模型文件会放在 `models/` 目录，该目录不会提交到 Git。

## 配置

程序会读取本地 `config.json`。该文件可能包含 ElevenLabs API Key、设备编号和个人偏好，已被 `.gitignore` 忽略，不会上传到仓库。

如需语音提醒，请在 GUI 中填写 ElevenLabs API Key，或自行创建本地 `config.json`。不要把真实 API Key 写入源码或提交到 Git。

## 本地数据

以下内容默认不提交：

- `.venv/`
- `config.json`
- `models/`
- `faces/`
- `tts_cache/`
- `face_map.json`

## 许可证

本项目使用 MIT License。详见 [LICENSE](LICENSE)。
